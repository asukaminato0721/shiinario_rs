use shiinario_assets::{
    Archive,
    project::{Cache, Project},
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "shiinario-test-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&p).unwrap();
        // Filename-only catalog detection does not execute or inspect this file.
        std::fs::write(p.join("RANDL_.exe"), []).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
const FIXTURE: &[u8] = include_bytes!("fixtures/minimal.war");
#[test]
fn configuration_versions_and_wana_catalog_mapping() {
    use shiinario_assets::{profile::Catalog, project::Config};
    use shiinario_core::EngineVersion;
    for (version, expected) in [
        ("2.36", EngineVersion::V2_36),
        ("2.47", EngineVersion::V2_47),
        ("2.48", EngineVersion::V2_48),
        ("2.49", EngineVersion::V2_49),
        ("2.46", EngineVersion::Unverified(246)),
        ("2.50", EngineVersion::Unverified(250)),
    ] {
        for name in ["椎名里緒", "Rio Shiina"] {
            let text = format!(
                "[{name} v{version}]\r\nWindowWidth=800\r\nWindowHeight=600\r\nArc=fixture.war\r\nScn=start.scn\r\n"
            );
            let (bytes, _, _) = encoding_rs::SHIFT_JIS.encode(&text);
            let config = Config::parse("game.ini".into(), &bytes).unwrap();
            assert_eq!(config.version, expected);
            assert_eq!(
                serde_json::to_value(config.version).unwrap(),
                format!("椎名里緒 v{version}")
            );
        }
    }
    assert_eq!(
        EngineVersion::from_config("椎名里緒 v2.35"),
        Some(EngineVersion::Unverified(235))
    );
    assert_eq!(
        EngineVersion::from_scheme(2350),
        Some(EngineVersion::Unverified(235))
    );
    assert!(EngineVersion::from_config("Other Engine v2.46").is_none());
    assert!(EngineVersion::from_config("椎名里緒 v2.46garbage").is_none());
    for section in [
        "Rio Shiina v2.48garbage",
        "Rio Shiina v2.4",
        "Rio Shiina v2.048",
        "Rio Shiina v2.xx",
        "Rio Shiina v3.48",
    ] {
        assert!(EngineVersion::from_config(section).is_none(), "{section}");
    }
    assert!(EngineVersion::from_scheme(-1).is_none());
    let t = Temp::new();
    std::fs::rename(t.0.join("RANDL_.exe"), t.0.join("WANA.EXE")).unwrap();
    let catalog = Catalog::builtin().unwrap();
    std::fs::write(t.0.join("SETUP.EXE"), b"not the game").unwrap();
    assert_eq!(
        catalog.game_executables(&t.0).unwrap(),
        [t.0.join("WANA.EXE")]
    );
    assert!(Arc::ptr_eq(
        &catalog.for_directory(&t.0).unwrap(),
        &catalog
            .profile("Wana ~Hakudaku Mamire no Houkago~")
            .unwrap()
    ));
}

#[test]
fn reference_archive_and_malformed_headers() {
    let t = Temp::new();
    let p = t.0.join("fixture.war");
    std::fs::write(&p, FIXTURE).unwrap();
    let a = Archive::open(&p).unwrap();
    assert_eq!(a.entries.len(), 1);
    let e = a.find("FIXTURE.TXT").unwrap();
    assert_eq!(a.read(e).unwrap(), b"synthetic asset fixture\n");
    for n in [0, 1, 8, 11, 12, 51, 55] {
        std::fs::write(&p, &FIXTURE[..n]).unwrap();
        assert!(Archive::open(&p).is_err(), "accepted truncation at {n}");
    }
    let mut bad = FIXTURE.to_vec();
    bad[8..12].copy_from_slice(&(0xf182ad82u32 ^ u32::MAX).to_le_bytes());
    std::fs::write(&p, &bad).unwrap();
    assert!(Archive::open(&p).is_err());
}

#[test]
fn unverified_configuration_reports_parse_failure_with_version() {
    use shiinario_assets::project::Config;
    let text =
        "[椎名里緒 v2.46]\nWindowWidth=0\nWindowHeight=600\nArc=fixture.war\nScn=start.scn\n";
    let (bytes, _, _) = encoding_rs::SHIFT_JIS.encode(text);
    let error = Config::parse("game.ini".into(), &bytes).unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("unsupported viewport 0x600"));
    assert!(message.contains("unverified ShiinaRio v2.46"));
    let temp = Temp::new();
    std::fs::write(temp.0.join("game.ini"), &bytes).unwrap();
    let error = Project::open(&temp.0).err().unwrap();
    let message = format!("{error:#}");
    assert!(message.contains("unsupported viewport 0x600"));
    assert!(message.contains("unverified ShiinaRio v2.46"));
}

#[test]
fn configuration_accepts_non_800x600_viewports() {
    use shiinario_assets::project::Config;
    use shiinario_core::{EngineVersion, Viewport};
    let text = "[椎名里緒 v2.50]\r\nWindowWidth=1280\r\nWindowHeight=720\r\nArc=fixture.war\r\nScn=start.scn\r\n";
    let (bytes, _, _) = encoding_rs::SHIFT_JIS.encode(text);
    let config = Config::parse("rio.ini".into(), &bytes).unwrap();
    assert_eq!(config.version, EngineVersion::Unverified(250));
    assert_eq!(config.viewport, Viewport::new(1280, 720).unwrap());
    let json = serde_json::to_value(&config).unwrap();
    assert_eq!(json["width"], 1280);
    assert_eq!(json["height"], 720);
    assert!(Viewport::new(0, 720).is_err());
    assert!(Viewport::new(1280, 0).is_err());
    assert!(Viewport::new(Viewport::MAX_DIMENSION + 1, 720).is_err());
}
#[test]
fn project_lookup_and_cache_budget() {
    let t = Temp::new();
    std::fs::write(t.0.join("FiXtUrE.WAR"), FIXTURE).unwrap();
    let (ini,_,_)=encoding_rs::SHIFT_JIS.encode("[椎名里緒 v2.47]\r\nWindowWidth=800\r\nWindowHeight=600\r\nArc=fixture.war\r\nScn=fixture.txt\r\n");
    std::fs::write(t.0.join("GAME.INI"), ini).unwrap();
    std::fs::write(t.0.join("a"), b"12").unwrap();
    std::fs::write(t.0.join("b"), b"345").unwrap();
    std::fs::write(t.0.join("c"), b"6789").unwrap();
    std::fs::create_dir(t.0.join("Release00")).unwrap();
    std::fs::write(t.0.join("Release00/Scene.WAR"), FIXTURE).unwrap();
    let project = Project::open(&t.0).unwrap();
    assert_eq!(project.archives.len(), 2);
    assert_eq!(
        project
            .read_with_archives("fixture.txt", &["release00\\scene.war".into()])
            .unwrap(),
        b"synthetic asset fixture\n"
    );
    assert!(
        project
            .read_with_archives("fixture.txt", &["scene.war".into()])
            .is_err()
    );
    assert_eq!(
        project.read("D\\FIXTURE.txt").unwrap(),
        b"synthetic asset fixture\n"
    );
    assert!(project.read("..\\fixture.txt").is_err());
    assert!(project.read_with_archives("fixture.txt", &[]).is_err());
    assert_eq!(
        project
            .read_with_archives(
                "D\\FIXTURE.TXT",
                &["missing.war".into(), "FIXTURE.war".into()]
            )
            .unwrap(),
        b"synthetic asset fixture\n"
    );
    assert!(
        project
            .read_with_archives("GAME.INI", &["fixture.war".into()])
            .is_err()
    );
    assert!(!project.loose_path_exists("fixture.txt").unwrap());
    assert!(!project.loose_path_exists("D\\GAME.INI").unwrap());
    assert!(project.loose_path_exists("game.ini").unwrap());
    assert!(project.loose_path_exists("..\\game.ini").is_err());
    std::fs::create_dir(t.0.join("Saves")).unwrap();
    std::fs::write(t.0.join("Saves/Slot.DAT"), b"state").unwrap();
    assert!(project.loose_path_exists("SAVES\\slot.dat").unwrap());
    assert!(project.loose_path_exists("saves").unwrap());
    let mut cache = Cache::new(5);
    let a = cache.read(&project, "A").unwrap();
    assert!(Arc::ptr_eq(&a, &cache.read(&project, "a").unwrap()));
    cache.read(&project, "b").unwrap();
    assert_eq!(cache.resident_bytes(), 5);
    cache.read(&project, "c").unwrap();
    assert_eq!(cache.resident_bytes(), 4);
    assert!(!Arc::ptr_eq(&a, &cache.read(&project, "a").unwrap()));
    let before = cache.resident_bytes();
    cache.read(&project, "fixture.txt").unwrap();
    assert_eq!(cache.resident_bytes(), before);
}
