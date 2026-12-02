//! Map optical discs to read-only Windows drive roots.
use anyhow::{Context, Result, ensure};
use shiinario_assets::{fs, project::normalize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DriveLetter(u8);

impl DriveLetter {
    fn parse(value: u8) -> Result<Self> {
        ensure!(value.is_ascii_alphabetic(), "invalid media drive letter");
        Ok(Self(value.to_ascii_uppercase()))
    }

    fn root(self) -> Vec<u8> {
        vec![self.0, b':', b'\\']
    }
}

#[derive(Default)]
pub(crate) struct Media {
    drives: BTreeMap<DriveLetter, PathBuf>,
    selected: Option<DriveLetter>,
}

impl Media {
    pub(crate) fn find(&mut self, game: &Path, name: &str) -> Result<Vec<u8>> {
        let mut roots = vec![game.to_owned()];
        roots.extend(optical_roots()?);
        self.find_in(&roots, name)
    }

    fn find_in(&mut self, roots: &[PathBuf], name: &str) -> Result<Vec<u8>> {
        for root in roots {
            if case_path(root, name)?.is_some_and(|path| fs::is_file(&path)) {
                let existing = self
                    .drives
                    .iter()
                    .find(|(_, path)| *path == root)
                    .map(|(&drive, _)| drive);
                let drive = match existing {
                    Some(drive) => drive,
                    None => {
                        let drive = (b'D'..=b'Z')
                            .map(DriveLetter)
                            .find(|drive| !self.drives.contains_key(drive))
                            .context("too many media drives")?;
                        self.drives.insert(drive, root.clone());
                        drive
                    }
                };
                return Ok(drive.root());
            }
        }
        Ok(Vec::new())
    }

    pub(crate) fn select(&mut self, root: &str) -> Result<()> {
        if matches!(root, "" | ".\\" | "./") {
            self.selected = None;
        } else {
            let bytes = root.as_bytes();
            ensure!(
                bytes.len() == 3 && bytes[1] == b':' && matches!(bytes[2], b'\\' | b'/'),
                "invalid media root"
            );
            let drive = DriveLetter::parse(bytes[0])?;
            ensure!(self.drives.contains_key(&drive), "unknown media drive");
            self.selected = Some(drive);
        }
        Ok(())
    }

    pub(crate) fn resolve(&self, name: &str) -> Result<Option<PathBuf>> {
        self.location(name)?
            .map(|(root, relative)| case_path(root, relative)?.context("media file not found"))
            .transpose()
    }

    pub(crate) fn exists(&self, name: &str) -> Result<Option<bool>> {
        self.location(name)?
            .map(|(root, relative)| {
                Ok(case_path(root, relative)?.is_some_and(|path| fs::is_file(&path)))
            })
            .transpose()
    }

    fn location<'a>(&self, name: &'a str) -> Result<Option<(&Path, &'a str)>> {
        let bytes = name.as_bytes();
        if bytes.get(1) != Some(&b':') {
            return Ok(None);
        }
        ensure!(
            bytes.len() > 3 && matches!(bytes[2], b'\\' | b'/'),
            "invalid media file path"
        );
        let drive = DriveLetter::parse(bytes[0])?;
        let root = self.drives.get(&drive).context("unknown media drive")?;
        Ok(Some((root, &name[3..])))
    }
}

fn case_path(root: &Path, name: &str) -> Result<Option<PathBuf>> {
    let name = normalize(name)?;
    let mut path = root.to_owned();
    for component in name.split('/') {
        if !fs::is_dir(&path) {
            return Ok(None);
        }
        let mut matched = None;
        for entry in fs::read_dir(&path)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().to_lowercase() == component {
                ensure!(
                    !entry.file_type()?.is_symlink(),
                    "symbolic link in media path"
                );
                ensure!(matched.is_none(), "ambiguous media filename");
                matched = Some(entry.path());
            }
        }
        match matched {
            Some(found) => path = found,
            None => return Ok(None),
        }
    }
    Ok(Some(path))
}

#[cfg(target_os = "linux")]
fn optical_roots() -> Result<Vec<PathBuf>> {
    Ok(mount_roots(&fs::read_to_string("/proc/self/mountinfo")?))
}

#[cfg(not(target_os = "linux"))]
fn optical_roots() -> Result<Vec<PathBuf>> {
    Ok(Vec::new())
}

#[cfg(any(target_os = "linux", test))]
fn mount_roots(mountinfo: &str) -> Vec<PathBuf> {
    let mut roots: Vec<_> = mountinfo
        .lines()
        .filter_map(|line| {
            let (fields, filesystem) = line.split_once(" - ")?;
            matches!(filesystem.split_whitespace().next()?, "udf" | "iso9660").then_some(())?;
            let path = fields.split_whitespace().nth(4)?;
            let path = path
                .replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\012", "\n")
                .replace("\\134", "\\");
            Some(PathBuf::from(path))
        })
        .collect();
    roots.sort();
    roots.dedup();
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optical_mounts_decode_paths_and_exclude_other_filesystems() {
        let mounts = "10 1 7:0 / /disc\\040one ro - udf /dev/loop0 ro\n\
                      11 1 7:1 / /disc-two ro - iso9660 /dev/loop1 ro\n\
                      12 1 8:1 / /ordinary rw - ext4 /dev/sda1 rw\n\
                      13 1 7:2 / /disc\\134040 ro - udf /dev/loop2 ro\n";
        assert_eq!(
            mount_roots(mounts),
            vec![
                PathBuf::from("/disc one"),
                PathBuf::from("/disc-two"),
                PathBuf::from("/disc\\040"),
            ]
        );
    }

    #[test]
    fn media_roots_are_stable_case_insensitive_and_confined() -> Result<()> {
        let root = std::env::temp_dir().join(format!("shiinario-media-{}", std::process::id()));
        fs::create_dir_all(root.join("game"))?;
        fs::create_dir_all(root.join("disc"))?;
        fs::write(root.join("disc/MARKER.BIN"), b"disc")?;
        let mut media = Media::default();
        let roots = [root.join("game"), root.join("disc")];
        let result = (|| -> Result<()> {
            assert_eq!(media.find_in(&roots, "marker.bin")?, b"D:\\");
            assert_eq!(media.find_in(&roots, "MARKER.bin")?, b"D:\\");
            assert_eq!(
                media.resolve("d:\\marker.bin")?,
                Some(root.join("disc/MARKER.BIN"))
            );
            assert_eq!(media.exists("D:/missing.bin")?, Some(false));
            assert_eq!(media.resolve("marker.bin")?, None);
            assert!(media.resolve("D:\\..\\game\\save.bin").is_err());
            assert!(media.resolve("E:\\marker.bin").is_err());
            assert!(media.select("/disc").is_err());
            media.select("D:\\")?;
            assert_eq!(media.find_in(&roots, "missing.bin")?, b"");
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(root.join("game"), root.join("disc/link"))?;
                assert!(media.resolve("D:\\link\\save.bin").is_err());
            }
            Ok(())
        })();
        fs::remove_dir_all(root)?;
        result
    }
}
