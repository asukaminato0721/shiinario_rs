//! Map optical discs and read-only ISO9660 images to Windows drive roots.
use anyhow::{Context, Result, ensure};
use shiinario_assets::{fs, project::normalize};
use std::{
    collections::BTreeMap,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const ISO_SECTOR: u64 = 2048;
const ISO_PVD_SECTOR: u64 = 16;
const MAX_VOLUME_DESCRIPTORS: u64 = 32;
const MAX_ISO_DIR_BYTES: usize = 16 * 1024 * 1024;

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MediaRoot {
    Directory(PathBuf),
    Iso9660(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MediaFile {
    HostPath(PathBuf),
    IsoExtent {
        iso: PathBuf,
        offset: u64,
        size: u64,
    },
}

impl MediaFile {
    pub(crate) fn len(&self) -> Result<u64> {
        match self {
            Self::HostPath(path) => Ok(fs::metadata(path)?.len()),
            Self::IsoExtent { size, .. } => Ok(*size),
        }
    }

    pub(crate) fn read_range(&self, position: u64, max_len: usize) -> Result<Vec<u8>> {
        if max_len == 0 {
            return Ok(Vec::new());
        }
        let (path, base_offset, declared_size) = match self {
            Self::HostPath(path) => (path.as_path(), 0u64, fs::metadata(path)?.len()),
            Self::IsoExtent { iso, offset, size } => (iso.as_path(), *offset, *size),
        };
        if position >= declared_size {
            return Ok(Vec::new());
        }
        let mut file = fs::File::open(path)?;
        let physical_len = file.metadata()?.len();
        let start = base_offset
            .checked_add(position)
            .context("media read offset overflow")?;
        if start >= physical_len {
            return Ok(Vec::new());
        }
        let remaining_logical = declared_size - position;
        let remaining_physical = physical_len - start;
        let to_read = remaining_logical
            .min(remaining_physical)
            .min(max_len as u64);
        file.seek(SeekFrom::Start(start))?;
        let mut bytes = Vec::with_capacity(to_read as usize);
        file.take(to_read).read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn read_all(&self, limit: usize) -> Result<Vec<u8>> {
        let size = self.len()?;
        ensure!(size <= limit as u64, "media file exceeds memory cap");
        self.read_range(0, size as usize)
    }
}

#[derive(Default)]
pub(crate) struct Media {
    drives: BTreeMap<DriveLetter, MediaRoot>,
    selected: Option<DriveLetter>,
}

impl Media {
    pub(crate) fn find(&mut self, game: &Path, name: &str) -> Result<Vec<u8>> {
        let mut roots = vec![MediaRoot::Directory(game.to_owned())];
        roots.extend(optical_roots()?.into_iter().map(MediaRoot::Directory));
        roots.extend(iso_roots(game)?.into_iter().map(MediaRoot::Iso9660));
        self.find_in(&roots, name)
    }

    fn find_in(&mut self, roots: &[MediaRoot], name: &str) -> Result<Vec<u8>> {
        for root in roots {
            if resolve_in_root(root, name)?.is_some() {
                let existing = self
                    .drives
                    .iter()
                    .find(|(_, candidate)| *candidate == root)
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

    pub(crate) fn resolve(&self, name: &str) -> Result<Option<MediaFile>> {
        self.location(name)?
            .map(|(root, relative)| {
                resolve_in_root(root, relative)?.context("media file not found")
            })
            .transpose()
    }

    pub(crate) fn exists(&self, name: &str) -> Result<Option<bool>> {
        self.location(name)?
            .map(|(root, relative)| Ok(resolve_in_root(root, relative)?.is_some()))
            .transpose()
    }

    fn location<'a>(&self, name: &'a str) -> Result<Option<(&MediaRoot, &'a str)>> {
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

fn resolve_in_root(root: &MediaRoot, name: &str) -> Result<Option<MediaFile>> {
    match root {
        MediaRoot::Directory(dir) => Ok(case_path(dir, name)?
            .filter(|path| fs::is_file(path))
            .map(MediaFile::HostPath)),
        MediaRoot::Iso9660(iso) => resolve_in_iso(iso, name),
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

#[derive(Clone, Copy)]
struct IsoDirEntry {
    lba: u32,
    size: u32,
    is_dir: bool,
}

fn iso_roots(game: &Path) -> Result<Vec<PathBuf>> {
    if !fs::is_dir(game) {
        return Ok(Vec::new());
    }
    let mut isos = Vec::new();
    for entry in fs::read_dir(game)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if !kind.is_symlink()
            && kind.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("iso"))
            && is_iso9660(&path)?
        {
            isos.push(path);
        }
    }
    isos.sort();
    Ok(isos)
}

fn is_iso9660(path: &Path) -> Result<bool> {
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() < (ISO_PVD_SECTOR + 1) * ISO_SECTOR {
        return Ok(false);
    }
    let mut magic = [0u8; 6];
    file.seek(SeekFrom::Start(ISO_PVD_SECTOR * ISO_SECTOR))?;
    file.read_exact(&mut magic)?;
    Ok(magic[0] == 1 && &magic[1..6] == b"CD001")
}

fn parse_root_record(sector: &[u8; ISO_SECTOR as usize]) -> Option<IsoDirEntry> {
    let rec = &sector[156..190];
    if rec[0] < 34 {
        return None;
    }
    let lba = u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]]);
    let size = u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]);
    Some(IsoDirEntry {
        lba,
        size,
        is_dir: (rec[25] & 0x02) != 0,
    })
}

fn is_joliet_escape(esc: &[u8]) -> bool {
    esc.starts_with(b"%/@") || esc.starts_with(b"%/C") || esc.starts_with(b"%/E")
}

fn read_iso_volumes(file: &mut fs::File) -> Result<Vec<(IsoDirEntry, bool)>> {
    let file_len = file.metadata()?.len();
    let mut pvd_root = None;
    let mut joliet_root = None;
    let mut sector_idx = ISO_PVD_SECTOR;
    let mut finished = false;
    let mut sector = [0u8; ISO_SECTOR as usize];

    while !finished && sector_idx < ISO_PVD_SECTOR + MAX_VOLUME_DESCRIPTORS {
        let offset = sector_idx * ISO_SECTOR;
        if offset + ISO_SECTOR > file_len {
            finished = true;
        } else {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut sector)?;
            if &sector[1..6] != b"CD001" || sector[0] == 0xff {
                finished = true;
            } else {
                if sector[0] == 1 && pvd_root.is_none() {
                    pvd_root = parse_root_record(&sector);
                } else if sector[0] == 2
                    && joliet_root.is_none()
                    && is_joliet_escape(&sector[88..120])
                {
                    joliet_root = parse_root_record(&sector);
                }
                sector_idx += 1;
            }
        }
    }

    let mut volumes = Vec::with_capacity(2);
    if let Some(root) = joliet_root {
        volumes.push((root, true));
    }
    if let Some(root) = pvd_root {
        volumes.push((root, false));
    }
    Ok(volumes)
}

fn decode_iso_name(raw: &[u8], joliet: bool) -> String {
    let decoded = if joliet {
        let units: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(raw).into_owned()
    };
    let without_version = decoded
        .split_once(';')
        .map_or(decoded.as_str(), |(base, _)| base);
    without_version
        .strip_suffix('.')
        .unwrap_or(without_version)
        .to_lowercase()
}

fn find_in_iso_dir(
    file: &mut fs::File,
    dir: IsoDirEntry,
    target: &str,
    joliet: bool,
) -> Result<Option<IsoDirEntry>> {
    let dir_len = dir.size as usize;
    ensure!(
        dir_len <= MAX_ISO_DIR_BYTES,
        "ISO9660 directory exceeds cap"
    );
    let file_len = file.metadata()?.len();
    let dir_offset = u64::from(dir.lba) * ISO_SECTOR;
    if dir_offset >= file_len {
        return Ok(None);
    }
    let to_read = (dir_len as u64).min(file_len - dir_offset) as usize;
    file.seek(SeekFrom::Start(dir_offset))?;
    let mut buf = vec![0u8; to_read];
    file.read_exact(&mut buf)?;

    let mut offset = 0usize;
    let mut matched = None;
    while offset < buf.len() && matched.is_none() {
        let rec_len = usize::from(buf[offset]);
        if rec_len == 0 {
            offset = ((offset / ISO_SECTOR as usize) + 1) * ISO_SECTOR as usize;
        } else if rec_len < 34 || offset + rec_len > buf.len() {
            offset = buf.len();
        } else {
            let rec = &buf[offset..offset + rec_len];
            let name_len = usize::from(rec[32]);
            if 33 + name_len <= rec_len {
                let raw_name = &rec[33..33 + name_len];
                let special = name_len == 1 && matches!(raw_name[0], 0 | 1);
                if !special && decode_iso_name(raw_name, joliet) == target {
                    matched = Some(IsoDirEntry {
                        lba: u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]]),
                        size: u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]),
                        is_dir: (rec[25] & 0x02) != 0,
                    });
                }
            }
            offset += rec_len;
        }
    }
    Ok(matched)
}

fn resolve_in_iso(iso: &Path, name: &str) -> Result<Option<MediaFile>> {
    let normalized = normalize(name)?;
    let components: Vec<&str> = normalized.split('/').collect();
    let mut file = fs::File::open(iso)?;
    let volumes = read_iso_volumes(&mut file)?;

    let mut found = None;
    for (root, joliet) in volumes {
        if found.is_none() {
            let mut current = Some(root);
            for (idx, component) in components.iter().enumerate() {
                let last = idx + 1 == components.len();
                current = match current {
                    Some(dir) if dir.is_dir => {
                        let next = find_in_iso_dir(&mut file, dir, component, joliet)?;
                        next.filter(|entry| if last { !entry.is_dir } else { entry.is_dir })
                    }
                    _ => None,
                };
            }
            if let Some(entry) = current {
                found = Some(MediaFile::IsoExtent {
                    iso: iso.to_owned(),
                    offset: u64::from(entry.lba) * ISO_SECTOR,
                    size: u64::from(entry.size),
                });
            }
        }
    }
    Ok(found)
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
        let roots = [
            MediaRoot::Directory(root.join("game")),
            MediaRoot::Directory(root.join("disc")),
        ];
        let result = (|| -> Result<()> {
            assert_eq!(media.find_in(&roots, "marker.bin")?, b"D:\\");
            assert_eq!(media.find_in(&roots, "MARKER.bin")?, b"D:\\");
            assert_eq!(
                media.resolve("d:\\marker.bin")?,
                Some(MediaFile::HostPath(root.join("disc/MARKER.BIN")))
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

    fn build_minimal_iso(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let root_lba: u32 = 18;
        let mut next_lba: u32 = 19;
        let mut dir_sector = vec![0u8; ISO_SECTOR as usize];
        let mut dir_off = 0usize;
        let mut file_sectors = Vec::new();
        for &(name, payload) in entries {
            let lba = next_lba;
            let sectors = payload.len().div_ceil(ISO_SECTOR as usize).max(1);
            next_lba += sectors as u32;
            let mut padded = payload.to_vec();
            padded.resize(sectors * ISO_SECTOR as usize, 0);
            file_sectors.extend_from_slice(&padded);

            let iso_name = format!("{name};1");
            let name_bytes = iso_name.as_bytes();
            let rec_len = (33 + name_bytes.len() + (name_bytes.len() % 2 == 0) as usize) as u8;
            let rec = &mut dir_sector[dir_off..dir_off + usize::from(rec_len)];
            rec[0] = rec_len;
            rec[2..6].copy_from_slice(&lba.to_le_bytes());
            rec[10..14].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            rec[32] = name_bytes.len() as u8;
            rec[33..33 + name_bytes.len()].copy_from_slice(name_bytes);
            dir_off += usize::from(rec_len);
        }

        let mut image = vec![0u8; (root_lba as usize + 1) * ISO_SECTOR as usize];
        let pvd = &mut image
            [(ISO_PVD_SECTOR * ISO_SECTOR) as usize..((ISO_PVD_SECTOR + 1) * ISO_SECTOR) as usize];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[156] = 34;
        pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
        pvd[166..170].copy_from_slice(&(ISO_SECTOR as u32).to_le_bytes());
        pvd[181] = 0x02;
        let term = &mut image[((ISO_PVD_SECTOR + 1) * ISO_SECTOR) as usize
            ..((ISO_PVD_SECTOR + 2) * ISO_SECTOR) as usize];
        term[0] = 0xff;
        term[1..6].copy_from_slice(b"CD001");
        image[(root_lba as usize) * ISO_SECTOR as usize
            ..(root_lba as usize + 1) * ISO_SECTOR as usize]
            .copy_from_slice(&dir_sector);
        image.extend_from_slice(&file_sectors);
        image
    }

    #[test]
    fn iso9660_images_in_game_directory_serve_read_only_media_files() -> Result<()> {
        let root = std::env::temp_dir().join(format!("shiinario-iso-{}", std::process::id()));
        fs::create_dir_all(&root)?;
        let iso_path = root.join("DISC.ISO");
        fs::write(
            &iso_path,
            build_minimal_iso(&[("MAHOST.BIN", b"hello-iso-disc")]),
        )?;
        let mut media = Media::default();
        let result = (|| -> Result<()> {
            assert_eq!(media.find(&root, "mahost.bin")?, b"D:\\");
            assert_eq!(media.exists("D:\\MAHOST.BIN")?, Some(true));
            assert_eq!(media.exists("D:\\missing.bin")?, Some(false));
            let resolved = media.resolve("d:\\mahost.bin")?.unwrap();
            assert_eq!(resolved.len()?, 14);
            assert_eq!(resolved.read_all(64)?, b"hello-iso-disc");
            assert_eq!(resolved.read_range(6, 3)?, b"iso");
            assert_eq!(resolved.read_range(100, 8)?, b"");
            Ok(())
        })();
        fs::remove_dir_all(root)?;
        result
    }
}
