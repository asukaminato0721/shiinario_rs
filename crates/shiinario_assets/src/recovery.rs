//! Recover WARC data from PE contents and x86 initialization patterns.
//! No game-name, file-size or executable-hash dispatch is used.
use crate::{compression, fs, profile::Profile};
use anyhow::{Context, Result, ensure};
use object::{
    LittleEndian as LE, pe,
    read::pe::{ImageNtHeaders, ImageOptionalHeader, PeFile},
};
use shiinario_core::EngineVersion;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

const MAX_EXE: usize = 128 * 1024 * 1024;
const KEY_PREFIX: &[u8] = b"Crypt Type Yoshikun - Copyright(C) 2000 Y.Yamada/STUDIO ";
const ENGINE_PREFIX: &[u8] = b"\x92\xc5\x96\xbc\x97\xa2\x8f\x8f v2.";
const ENGLISH_ENGINE_PREFIX: &[u8] = b"Rio Shiina v2.";
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

/// Return a recovered original executable path for GetModuleFileNameA.
pub fn engine_executable(directory: &Path) -> Result<PathBuf> {
    let executables = match in_directory(directory)? {
        Some(game) => game.executables,
        None => crate::profile::Catalog::builtin()?.game_executables(directory)?,
    };
    executables
        .into_iter()
        .next()
        .context("no original engine executable")
}

/// Return the original executable checksum used by SCN opcode 03c2.
pub fn engine_integrity(directory: &Path) -> Result<u32> {
    let executables = match in_directory(directory)? {
        Some(game) => game.executables,
        None => crate::profile::Catalog::builtin()?.game_executables(directory)?,
    };
    let mut checksum = None;
    for path in executables {
        let bytes = fs::read(&path)?;
        let value = integrity_from_executable(&bytes)
            .with_context(|| format!("reading engine integrity from {}", path.display()))?;
        ensure!(
            checksum.is_none_or(|previous| previous == value),
            "ambiguous engine integrity checksums"
        );
        checksum = Some(value);
    }
    checksum.context("no executable for engine integrity query")
}

fn integrity_from_executable(bytes: &[u8]) -> Result<u32> {
    ensure!(
        bytes.len() <= MAX_EXE,
        "executable exceeds recovery size limit"
    );
    let original = PeImage::parse(bytes)?;
    let decoded = original.unpack()?;
    let image = PeImage::parse(decoded.as_deref().unwrap_or(bytes))?;
    let sections = image.pe.section_table();
    let section_crc = |name: &[u8]| -> Result<Option<u32>> {
        sections
            .iter()
            .find(|section| section.name.split(|&byte| byte == 0).next() == Some(name))
            .map(|section| {
                let size = section.virtual_size.get(LE) as usize;
                ensure!(size <= MAX_EXE, "integrity section exceeds size limit");
                let raw_size = (section.size_of_raw_data.get(LE) as usize).min(size);
                let mut mapped = vec![0; size];
                mapped[..raw_size].copy_from_slice(slice(
                    image.bytes,
                    section.pointer_to_raw_data.get(LE) as usize,
                    raw_size,
                )?);
                Ok(crc32(&mapped))
            })
            .transpose()
    };
    // v2.47: 437661 checks .text, 4376ea checks .riox, and 408a0e
    // checks RT_ICON 1. Opcode 03c2 (41d030) returns their XOR.
    let text = section_crc(b".text")?.context("missing engine code section")?;
    let wrapper = section_crc(b".riox")?.unwrap_or(0);
    let directory = image
        .pe
        .data_directories()
        .resource_directory(image.bytes, &sections)?;
    let icon = directory
        .map(|directory| crate::icon::resource(directory, 3, Some(1), None))
        .transpose()?
        .flatten();
    let icon_crc = icon
        .map(|(entry, _)| {
            let size = entry.size.get(LE) as usize;
            ensure!(size <= MAX_EXE, "integrity resource exceeds size limit");
            let data = sections
                .pe_data_at(image.bytes, entry.offset_to_data.get(LE))
                .and_then(|data| data.get(..size))
                .context("integrity resource outside PE sections")?;
            Ok::<_, anyhow::Error>(crc32(data))
        })
        .transpose()?
        .unwrap_or(0);
    Ok(text ^ wrapper ^ icon_crc)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = flate2::Crc::new();
    crc.update(bytes);
    crc.sum()
}

pub(crate) fn from_executable(bytes: &[u8]) -> Result<Profile> {
    ensure!(
        bytes.len() <= MAX_EXE,
        "executable exceeds recovery size limit"
    );
    let image = PeImage::parse(bytes)?;
    match recover(&image) {
        Ok(profile) => Ok(profile),
        Err(plain_error) => {
            // Try the supported byte-transform wrapper after ordinary PE recovery.
            // Its range follows the PE headers/resources, not a game's file size.
            let Some(unpacked) = image.unpack()? else {
                return Err(plain_error);
            };
            recover(&PeImage::parse(&unpacked)?)
                .context("no supported WARC initialization patterns after unpacking")
        }
    }
}

pub(crate) struct RecoveredGame {
    pub profile: Arc<Profile>,
    pub executables: Vec<PathBuf>,
}

pub(crate) fn in_directory(directory: &Path) -> Result<Option<RecoveredGame>> {
    let mut executables = Vec::new();
    let mut profile: Option<Arc<Profile>> = None;
    for path in fs::executable_paths(directory)? {
        let file = fs::File::open(&path)?;
        if file.metadata()?.len() > MAX_EXE as u64 {
            continue;
        }
        let mut bytes = Vec::new();
        file.take(MAX_EXE as u64 + 1).read_to_end(&mut bytes)?;
        // Launchers, installers and unsupported engines are normal candidates.
        let Ok(candidate) = from_executable(&bytes) else {
            continue;
        };
        if let Some(previous) = &profile {
            ensure!(
                same_profile(previous, &candidate),
                "ambiguous recoverable WARC executables in {}",
                directory.display()
            );
        } else {
            profile = Some(Arc::new(candidate));
        }
        executables.push(path);
    }
    executables.sort();
    Ok(profile.map(|profile| RecoveredGame {
        profile,
        executables,
    }))
}

fn same_profile(a: &Profile, b: &Profile) -> bool {
    a.version == b.version
        && a.entry_name_size == b.entry_name_size
        && a.key == b.key
        && a.helper_key == b.helper_key
        && a.image == b.image
        && a.region == b.region
        && a.decode == b.decode
        && a.prefix_xor_key == b.prefix_xor_key
        && a.extra_crypt == b.extra_crypt
}

struct PeImage<'a> {
    bytes: &'a [u8],
    pe: PeFile<'a, pe::ImageNtHeaders32>,
    base: u32,
}

impl<'a> PeImage<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let pe = PeFile::<pe::ImageNtHeaders32>::parse(bytes)?;
        ensure!(
            pe.nt_headers().file_header().machine.get(LE) == pe::IMAGE_FILE_MACHINE_I386,
            "WARC recovery requires an x86 PE32 image"
        );
        let base = pe.nt_headers().optional_header().image_base() as u32;
        Ok(Self { bytes, pe, base })
    }

    fn offset(&self, address: u32) -> Result<usize> {
        let rva = address
            .checked_sub(self.base)
            .context("address precedes PE image")?;
        let (offset, _) = self
            .pe
            .section_table()
            .pe_file_range_at(rva)
            .context("WARC pointer is outside PE sections")?;
        Ok(offset as usize)
    }

    fn address(&self, offset: usize) -> Result<u32> {
        for section in self.pe.section_table().iter() {
            let raw = section.pointer_to_raw_data.get(LE) as usize;
            if offset >= raw && offset - raw < section.size_of_raw_data.get(LE) as usize {
                return self
                    .base
                    .checked_add(section.virtual_address.get(LE))
                    .and_then(|a| a.checked_add((offset - raw) as u32))
                    .context("PE address overflow");
            }
        }
        anyhow::bail!("file offset is outside PE sections")
    }

    fn pointed(&self, operand: usize) -> Result<usize> {
        self.offset(word_at(self.bytes, operand)?)
    }

    fn unpack(&self) -> Result<Option<Vec<u8>>> {
        if let Some(bytes) = self.unpack_rolling_xor()? {
            return Ok(Some(bytes));
        }
        let sections = self.pe.section_table();
        if sections.len() != 1 {
            return Ok(None);
        }
        let section = sections.iter().next().unwrap();
        if section.virtual_address.get(LE) != section.pointer_to_raw_data.get(LE) {
            return Ok(None);
        }
        let Some(resource) = self.pe.data_directory(pe::IMAGE_DIRECTORY_ENTRY_RESOURCE) else {
            return Ok(None);
        };
        let end = resource.virtual_address.get(LE) as usize;
        let optional = self.pe.nt_headers().optional_header();
        if end == 0 || optional.address_of_entry_point() as usize <= end {
            return Ok(None);
        }
        let start = self.pe.dos_header().nt_headers_offset() as usize
            + 24
            + self
                .pe
                .nt_headers()
                .file_header()
                .size_of_optional_header
                .get(LE) as usize
            + sections.len() * 40;
        if start >= end || end > self.bytes.len() {
            return Ok(None);
        }
        let mut bytes = self.bytes.to_vec();
        for (i, b) in bytes[start..end].iter_mut().enumerate() {
            *b = b
                .rotate_left(6)
                .wrapping_add(0xdd)
                .rotate_left(1)
                .wrapping_add(0xf4)
                .wrapping_add((end - start - i) as u8)
                .wrapping_add(7)
                .wrapping_add(0x9f)
                ^ 0x28;
        }
        Ok(Some(bytes))
    }

    /// Read one or two section ranges from the `.riox` entry stub. Do not execute x86 code.
    fn unpack_rolling_xor(&self) -> Result<Option<Vec<u8>>> {
        let entry_address = self
            .base
            .checked_add(
                self.pe
                    .nt_headers()
                    .optional_header()
                    .address_of_entry_point(),
            )
            .context("PE entry address overflow")?;
        let Ok(entry) = self.offset(entry_address) else {
            return Ok(None);
        };
        let Ok(stub) = slice(self.bytes, entry, 0x3c) else {
            return Ok(None);
        };
        if stub[..7] != *b"\x90\x53\x51\x52\x56\x57\xbe"
            || stub[11] != 0xb9
            || stub[16] != 0xbb
            || stub[21..28] != *b"\xb8\xff\xff\xff\xff\x33\xd2"
            || stub[28] != 0xe8
        {
            return Ok(None);
        }
        let target = |stub: &[u8], next: usize, operand: usize| -> Result<u32> {
            let displacement = word_at(stub, operand)? as i32;
            entry_address
                .checked_add(next as u32)
                .and_then(|address| address.checked_add_signed(displacement))
                .context("section decoder address overflow")
        };
        let decoder = target(stub, 33, 29)?;
        let (range_specs, checksum_at) = if let Ok(two_range) = slice(self.bytes, entry, 0x4a)
            && two_range[33] == 0xbe
            && two_range[38] == 0xb9
            && two_range[43] == 0xe8
            && two_range[48..53] == *b"\x83\xf0\xff\x5f\x3d"
            && two_range[57..62] == *b"\x5e\x5a\x59\x5b\xb8"
            && two_range[66..70] == *b"\x74\x01\xc3\xe9"
        {
            ensure!(
                decoder == target(two_range, 48, 44)?,
                "inconsistent section decoder calls"
            );
            (vec![(7usize, 12usize), (34, 39)], 53usize)
        } else if stub[33..38] == *b"\x83\xf0\xff\x5f\x3d"
            && stub[42..47] == *b"\x5e\x5a\x59\x5b\xb8"
            && stub[51..55] == *b"\x74\x01\xc3\xe9"
        {
            (vec![(7usize, 12usize)], 38usize)
        } else {
            return Ok(None);
        };
        let stub = slice(self.bytes, entry, checksum_at + 4)?;
        let routine = slice(self.bytes, self.offset(decoder)?, 39)?;
        ensure!(
            routine[..5] == *b"\x8b\xf8\x8d\x9c\x9b"
                && routine[9..31] == *b"\x8a\x16\x90\xc1\xe8\x08\x32\xd3\x81\xe7\xff\0\0\0\x88\x16\x33\xfa\x46\x33\x04\xbd"
                && routine[35..] == *b"\x49\x75\xda\xc3",
            "unsupported section decoder instructions"
        );
        let table = slice(self.bytes, self.offset(word_at(routine, 31)?)?, 1024)?;
        for i in 0..256 {
            let mut value = i as u32;
            for _ in 0..8 {
                value = (value >> 1) ^ if value & 1 != 0 { 0xedb88320 } else { 0 };
            }
            ensure!(
                word_at(table, i * 4)? == value,
                "invalid section decoder CRC table"
            );
        }
        let mut ranges = Vec::new();
        for (address_at, length_at) in range_specs {
            let address = word_at(stub, address_at)?;
            let length = word_at(stub, length_at)?;
            let section = self
                .pe
                .section_table()
                .iter()
                .find(|section| {
                    self.base.checked_add(section.virtual_address.get(LE)) == Some(address)
                        && length > 0
                        && length <= section.size_of_raw_data.get(LE)
                        && length <= section.virtual_size.get(LE)
                })
                .context("invalid encrypted section range")?;
            let start = section.pointer_to_raw_data.get(LE) as usize;
            slice(self.bytes, start, length as usize)?;
            let range = start..start + length as usize;
            ensure!(
                !range.contains(&entry),
                "section decoder overlaps encrypted data"
            );
            ensure!(
                ranges.iter().all(
                    |previous: &std::ops::Range<usize>| previous.end <= range.start
                        || range.end <= previous.start
                ),
                "encrypted section ranges overlap"
            );
            ranges.push(range);
        }
        let mut bytes = self.bytes.to_vec();
        let mut key = word_at(stub, 17)?;
        let increment = word_at(routine, 5)?;
        let mut crc = flate2::Crc::new();
        for range in ranges {
            for byte in &mut bytes[range.clone()] {
                key = key.wrapping_mul(5).wrapping_add(increment);
                *byte ^= key as u8;
            }
            crc.update(&bytes[range]);
        }
        ensure!(
            crc.sum() == word_at(stub, checksum_at)?,
            "decoded section checksum mismatch"
        );
        Ok(Some(bytes))
    }
}

fn matches<'a>(bytes: &'a [u8], needle: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
    bytes
        .windows(needle.len())
        .enumerate()
        .filter_map(move |(i, w)| (w == needle).then_some(i))
}

fn unique<T>(mut values: impl Iterator<Item = T>, what: &str) -> Result<T> {
    let value = values.next().with_context(|| format!("missing {what}"))?;
    ensure!(values.next().is_none(), "ambiguous {what}");
    Ok(value)
}

fn recover(image: &PeImage<'_>) -> Result<Profile> {
    let bytes = image.bytes;
    let mut versions = [ENGINE_PREFIX, ENGLISH_ENGINE_PREFIX]
        .into_iter()
        .flat_map(|prefix| matches(bytes, prefix).map(move |at| at + prefix.len()))
        .filter_map(|at| {
            let minor = bytes.get(at..at + 2)?;
            let minor = std::str::from_utf8(minor).ok()?;
            EngineVersion::from_config(&format!("椎名里緒 v2.{minor}"))
        });
    let version = versions
        .next()
        .context("missing ShiinaRio version banner")?;
    ensure!(
        versions.all(|v| v == version),
        "ambiguous ShiinaRio version"
    );
    recover_version(image, version).map_err(|error| match version.failure_context() {
        Some(context) => error.context(context),
        None => error,
    })
}

fn recover_version(image: &PeImage<'_>, version: EngineVersion) -> Result<Profile> {
    let bytes = image.bytes;
    let key_at = unique(matches(bytes, KEY_PREFIX), "crypt key template")?;
    let mut key = slice(bytes, key_at, 64)?.to_vec();
    ensure!(
        slice(bytes, key_at + 64, 1)? == [0],
        "invalid crypt key terminator"
    );
    let destination = image.address(key_at + 11)?.to_le_bytes();
    let date = unique(
        bytes.windows(12).enumerate().filter_map(|(at, code)| {
            // push date; push key + 11; call edi (lstrcpyA).
            if code[0] != 0x68
                || code[5] != 0x68
                || code[6..10] != destination
                || code[10..12] != [0xff, 0xd7]
            {
                return None;
            }
            let at = image.pointed(at + 1).ok()?;
            let date = slice(bytes, at, 9).ok()?;
            (date[8] == 0 && date[..8].iter().all(u8::is_ascii_digit)).then_some(&date[..8])
        }),
        "crypt date initialization",
    )?;
    key[11..19].copy_from_slice(date);
    key[19] = b' ';

    let (helper_key, crypt_image, region) = unique(
        matches(bytes, b"\x81\xe6\xff\xff\xff\x0f\x81\xfb\x80\0\0\0")
            .filter_map(|at| recover_helper(image, at).ok()),
        "WARC helper initialization",
    )?;
    let dialect = version.dialect();
    let decode = if dialect.has_decode_bin {
        recover_decoder(image)?
    } else {
        Vec::new()
    };
    let (prefix_xor_key, extra_crypt) = recover_extra_crypt_all(image, version)?;
    Ok(Profile {
        extra_crypt,
        version,
        entry_name_size: dialect.entry_name_size,
        key,
        helper_key,
        region,
        decode,
        image: crypt_image,
        prefix_xor_key,
    })
}

fn recover_extra_crypt_all(
    image: &PeImage<'_>,
    version: EngineVersion,
) -> Result<(Option<[u8; 64]>, Option<crate::extra_crypt::ExtraCrypt>)> {
    if let Some(plugin) = recover_v250_ypk_plugin(image)? {
        return Ok((None, Some(plugin)));
    }
    let prefix = recover_extra_crypt(image, version)?;
    Ok((prefix, None))
}

/// Detect v2.50 `YPK\x01`-packed MakiFesCrypt plugin preceded by its `"cdaudio\0"` config block
/// (seed 12 bytes before `YPK\x01`, PNG table bounds at header offsets `0x10` and `0x14`).
fn recover_v250_ypk_plugin(image: &PeImage<'_>) -> Result<Option<crate::extra_crypt::ExtraCrypt>> {
    let mut plugins =
        matches(image.bytes, b"YPK\x01").filter_map(|at| parse_v250_ypk_plugin_at(image.bytes, at));
    let first = plugins.next();
    ensure!(
        plugins.next().is_none(),
        "ambiguous v2.50 YPK extra crypt plugin"
    );
    Ok(first)
}

fn parse_v250_ypk_plugin_at(bytes: &[u8], at: usize) -> Option<crate::extra_crypt::ExtraCrypt> {
    let unpacked_size = (at >= 32).then(|| word_at(bytes, at + 4).ok()).flatten()? as usize;
    let has_cdaudio = matches(&bytes[at.saturating_sub(64)..at], b"cdaudio\0")
        .next()
        .is_some();
    if !has_cdaudio || !(0x40..=2 * 1024 * 1024).contains(&unpacked_size) {
        return None;
    }
    let seed = word_at(bytes, at - 12).ok()?;
    let max_packed = (bytes.len() - (at + 8)).min(2 * 1024 * 1024);
    let plugin = compression::zlib(&bytes[at + 8..at + 8 + max_packed], unpacked_size).ok()?;
    let png_start = word_at(&plugin, 0x10).ok()? as usize;
    let png_end = word_at(&plugin, 0x14).ok()? as usize;
    let png = plugin.get(png_start..png_end)?;
    png.starts_with(PNG)
        .then(|| crate::extra_crypt::ExtraCrypt::from_maki_fes(seed, png.to_vec()).ok())
        .flatten()
}

/// Detect any embedded KM6532 extra-crypt descriptor (`0x2001`). Never omit
/// an unrecognized extra-crypt program, or archive payloads would be corrupted.
fn recover_extra_crypt(image: &PeImage<'_>, version: EngineVersion) -> Result<Option<[u8; 64]>> {
    let descriptors: Vec<usize> = matches(image.bytes, b"\xf6\x05")
        .filter_map(|at| {
            // test byte ptr [extra crypt descriptor],1; jz initialization end.
            if slice(image.bytes, at + 6, 3).ok()? != [1, 0x0f, 0x84] {
                return None;
            }
            let descriptor = image.pointed(at + 2).ok()?;
            (word_at(image.bytes, descriptor).ok()? == 0x2001).then_some(descriptor)
        })
        .collect();
    if descriptors.is_empty() {
        ensure!(
            version != EngineVersion::V2_49,
            "missing supported v2.49 extra crypt program"
        );
        return Ok(None);
    }
    let descriptor = unique(descriptors.into_iter(), "extra crypt descriptor")?;
    let size = word_at(image.bytes, descriptor + 4)? as usize;
    let packed = word_at(image.bytes, descriptor + 20)? as usize;
    ensure!(
        size <= 65536 && packed <= 65536,
        "extra crypt program exceeds size limit"
    );
    let code = compression::zlib(slice(image.bytes, descriptor + 32, packed)?, size)?;
    ensure!(code.len() == size, "extra crypt program length mismatch");
    Ok(Some(prefix_xor_program(&code)?))
}

fn prefix_xor_program(code: &[u8]) -> Result<[u8; 64]> {
    // Recognize the KM6532 wrapper and its bounded XOR loop; do not execute it.
    ensure!(
        code.starts_with(b"\xe9\xfb\x04\0\0"),
        "unsupported extra crypt wrapper"
    );
    for pattern in [
        &b"\x81\x09\x02\x03\0\0"[..],           // enable pre-compression stages
        &b"\x81\x7d\x14\0\x02\0\0"[..],         // minimum length 512
        &b"\x83\xe1\x7e\x83\xc9\x01"[..],       // (length & 126) | 1
        &b"\x33\xf1\x53\x89\xb0\0\x01\0\0"[..], // XOR length at 256
    ] {
        ensure!(
            matches(code, pattern).next().is_some(),
            "unsupported extra crypt operation"
        );
    }
    let at = word_at(code, 0x24)? as usize;
    let program = slice(code, at, 37)?;
    ensure!(
        program[..9] == *b"\x3b\x03\x60\x3f\0\0\0\x10\x19"
            && program[13..] == *b"\x10\x18\x40\0\0\0\x71\x2a\x40\0\0\0\x82\x9b\x30\0\0\0\xd9\xdd\xff\xff\xff\xff",
        "unsupported extra crypt bytecode"
    );
    Ok(slice(code, word_at(program, 9)? as usize, 64)?.try_into()?)
}

fn recover_helper(image: &PeImage<'_>, at: usize) -> Result<([u32; 5], Vec<u8>, Vec<u8>)> {
    let bytes = image.bytes;
    let call = slice(bytes, at, 31)?;
    // jbe; lea eax/ecx/edx,[edi+4]; push helper; push register; call helper; add esp,8.
    ensure!(
        call[12] == 0x76
            && call[14] == 0x8d
            && matches!(call[15], 0x47 | 0x4f | 0x57)
            && call[16..18] == [4, 0x68]
            && call[22] == 0x50 + ((call[15] >> 3) & 7)
            && call[23] == 0xe8
            && call[28..31] == [0x83, 0xc4, 8],
        "unsupported helper call"
    );
    let helper_at = image.pointed(at + 18)?;
    let mut helper_key = [0; 5];
    for (i, word) in helper_key.iter_mut().enumerate() {
        *word = word_at(bytes, helper_at + i * 4)?;
    }
    let function = image.offset(
        image
            .address(at + 28)?
            .wrapping_add(word_at(bytes, at + 24)?),
    )?;
    let code = slice(bytes, function, 256)?;
    let png_at = unique(
        matches(code, b"\xc7\x44\x24").filter_map(|p| {
            let offset = image.pointed(function + p + 4).ok()?;
            let header = slice(bytes, offset, 29).ok()?;
            (header.starts_with(PNG)
                && header[16..24] == [0, 0, 0, 48, 0, 0, 0, 48]
                && header[24..26] == [8, 6])
            .then_some(offset)
        }),
        "helper region PNG",
    )?;
    let png = png_bytes(bytes, png_at)?;
    let mut region = image::load_from_memory_with_format(png, image::ImageFormat::Png)?
        .into_rgba8()
        .into_raw();
    ensure!(region.len() == 48 * 48 * 4, "invalid crypt region size");
    for pixel in region.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }

    // fmul [negative image length / 2^32]; call conversion; mov ecx/edx,image.
    let start = at.saturating_sub(96);
    let crypt_image = unique(
        matches(&bytes[start..at], b"\xdc\x0d").filter_map(|p| {
            let p = start + p;
            let ins = slice(bytes, p, 16).ok()?;
            if ins[6] != 0xe8 || !matches!(ins[11], 0xb9 | 0xba) {
                return None;
            }
            let factor = image.pointed(p + 2).ok()?;
            let mut len =
                -f64::from_le_bytes(slice(bytes, factor, 8).ok()?.try_into().ok()?) * 4294967296.0;
            if len == 1.0 {
                // v2.49 multiplies by a length returned from a small function
                // before scaling by -1 / 2^32. Follow that call, not a fixed address.
                let before = p.saturating_sub(48);
                let lengths = matches(&bytes[before..p], b"\xe8").filter_map(|q| {
                    let q = before + q;
                    let target = image
                        .address(q + 5)
                        .ok()?
                        .wrapping_add(word_at(bytes, q + 1).ok()?);
                    let code = slice(bytes, image.offset(target).ok()?, 11).ok()?;
                    (code[0] == 0xb8 && code[5..] == [0x25, 0xff, 0xff, 0, 0, 0xc3])
                        .then(|| word_at(code, 1).ok().map(|v| (v & 0xffff) as f64))?
                });
                len = unique(lengths, "crypt image length function").ok()?;
            }
            if !(1.0..=1048576.0).contains(&len) || len.fract() != 0.0 {
                return None;
            }
            let data = slice(bytes, image.pointed(p + 12).ok()?, len as usize).ok()?;
            (data.starts_with(PNG) || data.starts_with(b"\xff\xd8\xff")).then_some(data.to_vec())
        }),
        "crypt image reference",
    )?;
    Ok((helper_key, crypt_image, region))
}

fn png_bytes(bytes: &[u8], start: usize) -> Result<&[u8]> {
    let mut end = start + 8;
    loop {
        let chunk = slice(bytes, end, 8)?;
        let len = u32::from_be_bytes(chunk[..4].try_into()?) as usize;
        ensure!(len <= 65536, "crypt PNG chunk exceeds size limit");
        end = end
            .checked_add(12 + len)
            .context("crypt PNG range overflow")?;
        ensure!(end - start <= 65536, "crypt PNG exceeds size limit");
        let data = slice(bytes, start, end - start)?;
        if &chunk[4..] == b"IEND" {
            return Ok(data);
        }
    }
}

fn recover_decoder(image: &PeImage<'_>) -> Result<Vec<u8>> {
    unique(matches(image.bytes, b"\x6a\0\x68").filter_map(|at| {
        let code = slice(image.bytes, at, 13).ok()?;
        if code[7..9] != [0x50, 0xe8] { return None; }
        let data = image.pointed(at + 3).ok()?;
        let header = data.checked_sub(8)?;
        if slice(image.bytes, header, 8).ok()? != [0,32,0,0,0,32,0,0] { return None; }
        let decoded = compression::yh1(slice(image.bytes, data, 8192).ok()?, 8192).ok()?;
        // The supported runtime decoder stores its tree/state in this allocation.
        if !decoded.starts_with(b"\xe9\x7b\x10\0\0")
            || decoded.get(0x1099..0x10af)? != b"\x8d\xbd\xc0\x13\0\0\xb9\x40\x0c\0\0\x88\x07\x47\x49\x75\xfa\x8d\xb5\xf0\x12\0" {
            return None;
        }
        expand_decode(decoded).ok()
    }), "supported embedded WARC decoder")
}

fn slice(bytes: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    bytes
        .get(at..at.checked_add(len).context("executable range overflow")?)
        .context("truncated executable data")
}

fn word_at(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(slice(bytes, at, 4)?.try_into()?))
}

// The decoder expands another Huffman stream before applying the archive XOR.
// Its tree, remaining-bit count and expanded code are themselves part of the
// 8192-byte XOR table. A plain decompression of the inner code is insufficient.
struct RuntimeHuffman {
    code: Vec<u8>,
    pos: usize,
    word: u32,
    left: u32,
    nodes: Vec<[u32; 2]>,
}

impl RuntimeHuffman {
    fn bit(&mut self) -> Result<u32> {
        self.left -= 1;
        let bit = (self.word >> self.left) & 1;
        if self.left == 0 {
            self.word = word_at(&self.code, self.pos)?;
            self.pos += 4;
            self.left = 32;
        }
        Ok(bit)
    }

    fn node(&mut self, depth: usize) -> Result<u32> {
        ensure!(depth <= 255, "decoder Huffman tree too deep");
        if self.bit()? == 0 {
            let mut value = 0;
            for _ in 0..8 {
                value = value * 2 + self.bit()?;
            }
            return Ok(value);
        }
        ensure!(self.nodes.len() < 255, "decoder Huffman tree too large");
        let index = self.nodes.len();
        self.nodes.push([0; 2]);
        let left = self.node(depth + 1)?;
        let right = self.node(depth + 1)?;
        self.nodes[index] = [left, right];
        Ok(index as u32 + 256)
    }
}

fn expand_decode(code: Vec<u8>) -> Result<Vec<u8>> {
    ensure!(code.len() == 8192, "invalid decoder allocation size");
    let size = word_at(&code, 0x12f0)? as usize;
    ensure!(size > 0 && size <= 0xc40, "invalid inner decoder size");
    let mut h = RuntimeHuffman {
        word: word_at(&code, 0x12f4)?,
        code,
        pos: 0x12f8,
        left: 32,
        nodes: Vec::new(),
    };
    // Original code clears this range before reading the compressed stream.
    h.code[0x13c0..].fill(0);
    let root = h.node(0)?;
    let mut output = Vec::with_capacity(size);
    for _ in 0..size {
        let mut symbol = root;
        while symbol >= 256 {
            let bit = h.bit()? as usize;
            symbol = h.nodes[(symbol - 256) as usize][bit];
        }
        output.push(symbol as u8);
    }
    for (i, [left, right]) in h.nodes.iter().enumerate() {
        let at = (i + 256) * 4;
        h.code[0x20 + at..0x24 + at].copy_from_slice(&left.to_le_bytes());
        h.code[0x81c + at..0x820 + at].copy_from_slice(&right.to_le_bytes());
    }
    h.code[0x1018..0x101c].copy_from_slice(&root.to_le_bytes());
    h.code[0x101c..0x1020].copy_from_slice(&h.left.to_le_bytes());
    h.code[0x13c0..0x13c0 + size].copy_from_slice(&output);
    Ok(h.code)
}

/// Validated BCD `YYYYMMDD` build date stored at `DecodeBin[0x1020..0x1024]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecodeDate(u32);

impl DecodeDate {
    pub fn from_bcd(value: u32) -> Option<Self> {
        let mut digits = [0u32; 8];
        let mut valid_nibbles = true;
        for (i, slot) in digits.iter_mut().enumerate() {
            let nibble = (value >> ((7 - i) * 4)) & 0x0f;
            if nibble > 9 {
                valid_nibbles = false;
            }
            *slot = nibble;
        }
        if !valid_nibbles {
            return None;
        }
        let year = digits[0] * 1000 + digits[1] * 100 + digits[2] * 10 + digits[3];
        let month = digits[4] * 10 + digits[5];
        let day = digits[6] * 10 + digits[7];
        let max_day = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                    29
                } else {
                    28
                }
            }
            _ => 0,
        };
        ((2000..=2035).contains(&year) && day >= 1 && day <= max_day).then_some(Self(value))
    }

    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DateEvidence {
    pub archive: String,
    pub entry: String,
    pub offset: usize,
    pub kind: String,
    pub candidate_hex: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DateFinding {
    pub date: u32,
    pub date_hex: String,
    pub original_date: u32,
    pub changed: bool,
    pub evidence: Vec<DateEvidence>,
}

/// Automatically recover the `DecodeBin` build date (`0x1020` dword) from structural
/// invariants across archive entries whose Decrypt2 selector hits `0x1020`:
/// - S25 frame offset tables (zero unused slots) and contiguous row offset tables
/// - Ogg / OGV page CRC-32 checks
/// - Shift-JIS / UTF-8 scenario text validity
pub fn find_decode_date(archives: &[crate::Archive]) -> Result<Option<DateFinding>> {
    let Some(current_date) = archives
        .iter()
        .find_map(|archive| archive.profile.decode_date())
    else {
        return Ok(None);
    };
    let hits = collect_date_hits(archives);
    if hits.is_empty() {
        return Ok(None);
    }

    let mut votes: std::collections::BTreeMap<u32, Vec<DateEvidence>> =
        std::collections::BTreeMap::new();

    for hit in hits.iter().filter(|h| h.data.starts_with(b"S25\0")) {
        for &offset in &hit.offsets {
            if let Some((candidate, kind)) =
                derive_s25_date_candidate(&hit.data, offset, current_date)
            {
                votes
                    .entry(candidate.raw())
                    .or_default()
                    .push(DateEvidence {
                        archive: hit.archive.clone(),
                        entry: hit.entry.clone(),
                        offset,
                        kind: kind.to_owned(),
                        candidate_hex: format!("{:#010x}", candidate.raw()),
                    });
            }
        }
    }

    let candidate_dates: Vec<u32> = if votes.is_empty() {
        all_bcd_dates(2005, 2026)
    } else {
        votes
            .keys()
            .copied()
            .chain(std::iter::once(current_date))
            .collect()
    };
    for hit in &hits {
        record_ogg_evidence(hit, current_date, &candidate_dates, &mut votes);
    }

    let txt_hits: Vec<&DateHit> = hits
        .iter()
        .filter(|h| h.entry.to_ascii_lowercase().ends_with(".txt"))
        .collect();
    let best = votes
        .into_iter()
        .filter(|(cand, _)| {
            txt_hits
                .iter()
                .all(|h| verify_text_with_date(&h.data, &h.offsets, current_date, *cand))
        })
        .max_by_key(|(cand, evidence)| (evidence.len(), usize::from(*cand == current_date)));

    Ok(best.map(|(date, evidence)| DateFinding {
        date,
        date_hex: format!("{date:#010x}"),
        original_date: current_date,
        changed: date != current_date,
        evidence,
    }))
}

struct DateHit {
    archive: String,
    entry: String,
    data: Vec<u8>,
    offsets: Vec<usize>,
}

fn collect_date_hits(archives: &[crate::Archive]) -> Vec<DateHit> {
    archives
        .iter()
        .filter(|archive| archive.profile.decode_date().is_some())
        .flat_map(|archive| {
            let archive_name = archive
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            archive
                .entries
                .iter()
                .filter(|entry| entry.flags & 0x6000_0000 != 0 && entry.unpacked_size >= 1024)
                .filter_map(move |entry| {
                    let data = archive.read(entry).ok().filter(|d| d.len() >= 1024)?;
                    let offsets = decode_date_offsets(&data);
                    (!offsets.is_empty()).then(|| DateHit {
                        archive: archive_name.clone(),
                        entry: entry.name.clone(),
                        data,
                        offsets,
                    })
                })
        })
        .collect()
}

fn record_ogg_evidence(
    hit: &DateHit,
    current_date: u32,
    candidates: &[u32],
    votes: &mut std::collections::BTreeMap<u32, Vec<DateEvidence>>,
) {
    let Some(ogg_start) = ogg_payload_offset(&hit.data) else {
        return;
    };
    let matching: Vec<usize> = hit
        .offsets
        .iter()
        .copied()
        .filter(|&off| off >= ogg_start)
        .collect();
    if matching.is_empty() {
        return;
    }
    for &cand in candidates {
        if verify_ogg_with_date(&hit.data, ogg_start, &matching, current_date, cand) {
            votes.entry(cand).or_default().push(DateEvidence {
                archive: hit.archive.clone(),
                entry: hit.entry.clone(),
                offset: matching[0],
                kind: "ogg_crc".into(),
                candidate_hex: format!("{cand:#010x}"),
            });
        }
    }
}

fn decode_date_offsets(data: &[u8]) -> Vec<usize> {
    (256..512)
        .step_by(4)
        .filter_map(|i| {
            let selector = u32::from_le_bytes(data[i..i + 4].try_into().ok()?) & 0x1ffc;
            (selector == 0x1020).then_some(i + 256)
        })
        .collect()
}

fn derive_s25_date_candidate(
    data: &[u8],
    offset: usize,
    current_date: u32,
) -> Option<(DecodeDate, &'static str)> {
    let count = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
    let table_end = 8usize.checked_add(count.checked_mul(4)?)?;
    if table_end > data.len() {
        return None;
    }
    let current_word = u32::from_le_bytes(data.get(offset..offset + 4)?.try_into().ok()?);

    if offset >= 8 && offset + 4 <= table_end {
        let candidate = (current_word as usize >= data.len())
            .then(|| DecodeDate::from_bcd(current_date ^ current_word))
            .flatten()?;
        return verify_s25_with_date(data, offset, current_date, candidate.raw())
            .then_some((candidate, "s25_unused_frame_slot"));
    }

    (0..count).find_map(|slot| {
        derive_s25_row_candidate(data, table_end, slot, offset, current_word, current_date)
    })
}

fn derive_s25_row_candidate(
    data: &[u8],
    table_end: usize,
    slot: usize,
    offset: usize,
    current_word: u32,
    current_date: u32,
) -> Option<(DecodeDate, &'static str)> {
    let frame_off =
        u32::from_le_bytes(data.get(8 + slot * 4..12 + slot * 4)?.try_into().ok()?) as usize;
    if frame_off < table_end || frame_off + 20 > data.len() {
        return None;
    }
    let height =
        u32::from_le_bytes(data.get(frame_off + 4..frame_off + 8)?.try_into().ok()?) as usize;
    let rows_start = frame_off + 20;
    let rows_end = rows_start.checked_add(height.checked_mul(4)?)?;
    if offset < rows_start || offset + 4 > rows_end || rows_end > data.len() {
        return None;
    }
    let row_index = (offset - rows_start) / 4;
    if row_index == 0 {
        return None;
    }
    let prev_pos = u32::from_le_bytes(data.get(offset - 4..offset)?.try_into().ok()?) as usize;
    let prev_len = u16::from_le_bytes(data.get(prev_pos..prev_pos + 2)?.try_into().ok()?) as usize;
    let expected_pos = prev_pos.checked_add(2)?.checked_add(prev_len)?;
    if expected_pos >= data.len() {
        return None;
    }
    let date = DecodeDate::from_bcd(current_date ^ current_word ^ (expected_pos as u32))?;
    verify_s25_with_date(data, offset, current_date, date.raw()).then_some((date, "s25_row_offset"))
}

fn verify_s25_with_date(data: &[u8], offset: usize, current_date: u32, candidate: u32) -> bool {
    let mut patched = data.to_vec();
    let delta = current_date ^ candidate;
    let word = u32::from_le_bytes(patched[offset..offset + 4].try_into().unwrap()) ^ delta;
    patched[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    let Ok(frames) = crate::image::frames(&patched) else {
        return false;
    };
    frames
        .first()
        .is_some_and(|frame| crate::image::decode(&patched, frame.index).is_ok())
}

fn ogg_payload_offset(data: &[u8]) -> Option<usize> {
    if data.starts_with(b"OggS") {
        return Some(0);
    }
    if data.starts_with(b"OGV\0") && data.get(12..16) == Some(b"fmt ") {
        let fmt_len = u32::from_le_bytes(data.get(16..20)?.try_into().ok()?) as usize;
        let data_pos = 20usize.checked_add(fmt_len)?;
        if data.get(data_pos..data_pos + 4) == Some(b"data")
            && data.get(data_pos + 8..data_pos + 12) == Some(b"OggS")
        {
            return Some(data_pos + 8);
        }
    }
    None
}

fn ogg_crc32(page: &[u8]) -> u32 {
    let mut crc = 0u32;
    for (idx, &byte) in page.iter().enumerate() {
        let input = if (22..26).contains(&idx) { 0 } else { byte };
        crc ^= u32::from(input) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn verify_ogg_with_date(
    data: &[u8],
    ogg_start: usize,
    offsets: &[usize],
    current_date: u32,
    candidate: u32,
) -> bool {
    let delta = current_date ^ candidate;
    let mut patched = data.to_vec();
    for &offset in offsets {
        let word = u32::from_le_bytes(patched[offset..offset + 4].try_into().unwrap()) ^ delta;
        patched[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut pos = ogg_start;
    let mut checked = false;
    let mut valid = true;
    while valid && pos + 27 <= patched.len() && &patched[pos..pos + 4] == b"OggS" {
        let segs = patched[pos + 26] as usize;
        let Some(lacing) = patched.get(pos + 27..pos + 27 + segs) else {
            return false;
        };
        let body_len: usize = lacing.iter().map(|&b| usize::from(b)).sum();
        let page_end = pos + 27 + segs + body_len;
        if page_end > patched.len() {
            return false;
        }
        let spans_hit = offsets.iter().any(|&off| off >= pos && off + 4 <= page_end);
        if spans_hit {
            let stored = u32::from_le_bytes(patched[pos + 22..pos + 26].try_into().unwrap());
            if ogg_crc32(&patched[pos..page_end]) != stored {
                valid = false;
            } else {
                checked = true;
            }
        }
        pos = page_end;
    }
    valid && checked
}

fn verify_text_with_date(
    data: &[u8],
    offsets: &[usize],
    current_date: u32,
    candidate: u32,
) -> bool {
    let delta = current_date ^ candidate;
    let mut patched = data.to_vec();
    for &offset in offsets {
        let word = u32::from_le_bytes(patched[offset..offset + 4].try_into().unwrap()) ^ delta;
        patched[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    if let Ok(utf8) = std::str::from_utf8(&patched) {
        return !utf8
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'));
    }
    let (decoded, _, bad) = encoding_rs::SHIFT_JIS.decode(&patched);
    !bad && !decoded
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'))
}

fn all_bcd_dates(start_year: u32, end_year: u32) -> Vec<u32> {
    let mut dates = Vec::new();
    for year in start_year..=end_year {
        for month in 1..=12 {
            for day in 1..=31 {
                let bcd = ((year / 1000) << 28)
                    | (((year / 100) % 10) << 24)
                    | (((year / 10) % 10) << 20)
                    | ((year % 10) << 16)
                    | ((month / 10) << 12)
                    | ((month % 10) << 8)
                    | ((day / 10) << 4)
                    | (day % 10);
                if DecodeDate::from_bcd(bcd).is_some() {
                    dates.push(bcd);
                }
            }
        }
    }
    dates
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn put(bytes: &mut [u8], at: usize, data: &[u8]) {
        bytes[at..at + data.len()].copy_from_slice(data);
    }

    // Synthetic PE with independent raw offsets, RVA, image base and payload.
    // No original game data or catalog entry is needed to exercise discovery.
    fn fixture(raw: usize, base: u32, date: &[u8; 8]) -> Vec<u8> {
        let mut bytes = vec![0; raw + 0x2000];
        put(&mut bytes, 0, b"MZ");
        put(&mut bytes, 0x3c, &0x80u32.to_le_bytes());
        put(&mut bytes, 0x80, b"PE\0\0\x4c\x01\x01\0");
        put(&mut bytes, 0x94, &0xe0u16.to_le_bytes());
        put(&mut bytes, 0x98, &0x10bu16.to_le_bytes());
        put(&mut bytes, 0xb4, &base.to_le_bytes());
        put(&mut bytes, 0xd4, &(raw as u32).to_le_bytes());
        put(&mut bytes, 0xf4, &16u32.to_le_bytes());
        for (off, value) in [(8, 0x2000), (12, 0x5000), (16, 0x2000), (20, raw as u32)] {
            put(&mut bytes, 0x178 + off, &value.to_le_bytes());
        }
        let address = |offset: u32| (base + 0x5000 + offset).to_le_bytes();
        let data = &mut bytes[raw..];
        put(data, 0, ENGINE_PREFIX);
        put(data, ENGINE_PREFIX.len(), b"36\0");
        put(data, 0x40, KEY_PREFIX);
        put(data, 0x40 + KEY_PREFIX.len(), b"01234567");
        put(data, 0x100, date);
        put(data, 0x200, b"\x68");
        put(data, 0x201, &address(0x100));
        put(data, 0x205, b"\x68");
        put(data, 0x206, &address(0x4b));
        put(data, 0x20a, b"\xff\xd7");
        // Image-length scaling and data reference before the helper call.
        put(data, 0x2d0, b"\xdc\x0d");
        put(data, 0x2d2, &address(0x800));
        put(data, 0x2d6, b"\xe8\0\0\0\0\xba");
        put(data, 0x2dc, &address(0xa00));
        put(
            data,
            0x300,
            b"\x81\xe6\xff\xff\xff\x0f\x81\xfb\x80\0\0\0\x76\x20\x8d\x4f\x04\x68",
        );
        put(data, 0x312, &address(0x900));
        put(data, 0x316, b"\x51\xe8");
        put(data, 0x318, &(0x500u32 - 0x31c).to_le_bytes());
        put(data, 0x31c, b"\x83\xc4\x08");
        put(data, 0x500, b"\xc7\x44\x24\x68");
        put(data, 0x504, &address(0xa00));
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(48, 48, image::Rgba([12, 34, 56, 255]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let png = png.into_inner();
        put(
            data,
            0x800,
            &(-(png.len() as f64) / 4294967296.0).to_le_bytes(),
        );
        put(data, 0x900, &[1; 20]);
        put(data, 0xa00, &png);
        bytes
    }

    #[test]
    fn discovers_relocated_data_without_size_or_hash_dispatch() -> Result<()> {
        let expected = from_executable(&fixture(0x200, 0x400000, b"20260920"))?;
        assert_eq!(&expected.key[11..19], b"20260920");
        assert_eq!(expected.helper_key, [0x01010101; 5]);
        assert_eq!(&expected.region[..4], &[56, 34, 12, 255]);
        let mut relocated = fixture(0x700, 0x1200000, b"20260920");
        relocated.extend_from_slice(b"unrelated overlay changes file size and hash");
        assert!(same_profile(&expected, &from_executable(&relocated)?));
        // A bad operand must not be rescued with guessed offsets or a key table.
        put(&mut relocated, 0x700 + 0x201, &u32::MAX.to_le_bytes());
        assert!(from_executable(&relocated).is_err());
        Ok(())
    }

    fn rolling_xor_fixture(raw: usize, base: u32, seed: u32, increment: u32) -> Vec<u8> {
        let mut bytes = fixture(raw, base, b"20261027");
        bytes[raw..raw + 0x40].fill(0);
        put(&mut bytes, raw, b"Rio Shiina v2.36\0");
        put(&mut bytes, 0x86, &3u16.to_le_bytes());
        put(&mut bytes, 0xa8, &0x9000u32.to_le_bytes());
        for (index, rva, offset, length) in [
            (0, 0x5000u32, raw, 0x1000u32),
            (1, 0x7000, raw + 0x1000, 0x400),
            (2, 0x9000, raw + 0x1800, 0x800),
        ] {
            for (field, value) in [(8, length), (12, rva), (16, length), (20, offset as u32)] {
                put(&mut bytes, 0x178 + index * 40 + field, &value.to_le_bytes());
            }
        }
        let entry = raw + 0x1800;
        let stub = &mut bytes[entry..];
        put(stub, 0, b"\x90\x53\x51\x52\x56\x57\xbe");
        put(stub, 7, &(base + 0x5000).to_le_bytes());
        stub[11] = 0xb9;
        put(stub, 12, &0x1000u32.to_le_bytes());
        stub[16] = 0xbb;
        put(stub, 17, &seed.to_le_bytes());
        put(stub, 21, b"\xb8\xff\xff\xff\xff\x33\xd2\xe8");
        put(stub, 29, &(0x50u32 - 33).to_le_bytes());
        stub[33] = 0xbe;
        put(stub, 34, &(base + 0x7000).to_le_bytes());
        stub[38] = 0xb9;
        put(stub, 39, &0x400u32.to_le_bytes());
        stub[43] = 0xe8;
        put(stub, 44, &(0x50u32 - 48).to_le_bytes());
        put(stub, 48, b"\x83\xf0\xff\x5f\x3d");
        put(stub, 57, b"\x5e\x5a\x59\x5b\xb8\0\0\0\0\x74\x01\xc3\xe9");
        put(stub, 70, &(-0x4000i32 - 74).to_le_bytes());
        put(stub, 0x50, b"\x8b\xf8\x8d\x9c\x9b");
        put(stub, 0x55, &increment.to_le_bytes());
        put(
            stub,
            0x59,
            b"\x8a\x16\x90\xc1\xe8\x08\x32\xd3\x81\xe7\xff\0\0\0\x88\x16\x33\xfa\x46\x33\x04\xbd",
        );
        put(stub, 0x6f, &(base + 0x9080).to_le_bytes());
        put(stub, 0x73, b"\x49\x75\xda\xc3");
        for i in 0..256 {
            let mut value = i as u32;
            for _ in 0..8 {
                value = (value >> 1) ^ if value & 1 != 0 { 0xedb88320 } else { 0 };
            }
            put(stub, 0x80 + i * 4, &value.to_le_bytes());
        }
        let mut key = seed;
        let mut crc = flate2::Crc::new();
        for range in [raw..raw + 0x1000, raw + 0x1000..raw + 0x1400] {
            crc.update(&bytes[range.clone()]);
            for byte in &mut bytes[range] {
                key = key.wrapping_mul(5).wrapping_add(increment);
                *byte ^= key as u8;
            }
        }
        put(&mut bytes, entry + 53, &crc.sum().to_le_bytes());
        bytes
    }

    #[test]
    fn integrity_uses_virtual_section_sizes_and_checks_decoded_bytes() -> Result<()> {
        let mut bytes = fixture(0x400, 0x400000, b"20261202");
        put(&mut bytes, 0x178, b".text\0\0\0");
        put(&mut bytes, 0x180, &9u32.to_le_bytes());
        put(&mut bytes, 0x188, &16u32.to_le_bytes());
        put(&mut bytes, 0x400, b"123456789ignored");
        assert_eq!(integrity_from_executable(&bytes)?, 0xcbf43926);

        put(&mut bytes, 0x86, &2u16.to_le_bytes());
        put(&mut bytes, 0x1a0, b".riox\0\0\0");
        for (offset, value) in [(8, 4u32), (12, 0x7000), (16, 2), (20, 0x500)] {
            put(&mut bytes, 0x1a0 + offset, &value.to_le_bytes());
        }
        put(&mut bytes, 0x500, &[0; 2]);
        assert_eq!(integrity_from_executable(&bytes)?, 0xcbf43926 ^ 0x2144df1c);
        assert!(integrity_from_executable(&bytes[..0x501]).is_err());

        let mut packed = rolling_xor_fixture(0x400, 0x400000, 0x12345678, 0x3711);
        put(&mut packed, 0x178, b".text\0\0\0");
        put(&mut packed, 0x1a0, b".rdata\0\0");
        put(&mut packed, 0x1c8, b".riox\0\0\0");
        let decoded = PeImage::parse(&packed)?.unpack()?.unwrap();
        let expected = crc32(&decoded[0x400..0x1400]) ^ crc32(&decoded[0x1c00..0x2400]);
        assert_eq!(integrity_from_executable(&packed)?, expected);
        Ok(())
    }

    #[test]
    fn recovers_rolling_xor_sections_with_english_version_banner() -> Result<()> {
        for (raw, base, seed, increment) in [
            (0x200, 0x400000, 0xe5b9abd3, 0x3711),
            (0x700, 0x1200000, 0x12345678, 0x1357),
        ] {
            let bytes = rolling_xor_fixture(raw, base, seed, increment);
            let expected = from_executable(&fixture(raw, base, b"20261027"))?;
            assert!(same_profile(&expected, &from_executable(&bytes)?));
            for offset in [
                raw + 0x80,
                raw + 0x1100,
                raw + 0x1800 + 53,
                raw + 0x1800 + 0x50,
                raw + 0x1800 + 0x80,
            ] {
                let mut bad = bytes.clone();
                bad[offset] ^= 1;
                assert!(
                    from_executable(&bad).is_err(),
                    "accepted corruption at {offset:x}"
                );
            }
            for (offset, value) in [
                (7, u32::MAX),
                (12, u32::MAX),
                (34, base + 0x5000),
                (44, u32::MAX),
                (0x6f, u32::MAX),
            ] {
                let mut bad = bytes.clone();
                put(&mut bad, raw + 0x1800 + offset, &value.to_le_bytes());
                assert!(
                    from_executable(&bad).is_err(),
                    "accepted invalid operand at {offset:x}"
                );
            }
        }
        Ok(())
    }

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    impl Temp {
        fn new(label: &str) -> Result<Self> {
            let directory = std::env::temp_dir()
                .join(format!("shiinario-recovery-{}-{label}", std::process::id()));
            fs::create_dir(&directory)?;
            Ok(Self(directory))
        }
    }

    #[test]
    fn default_discovery_ignores_names_and_compares_extracted_profiles() -> Result<()> {
        let temp = Temp::new("discovery")?;
        fs::write(temp.0.join("SETUP.EXE"), b"unrelated launcher")?;
        assert!(in_directory(&temp.0)?.is_none());
        let bytes = fixture(0x400, 0x800000, b"20260920");
        fs::write(temp.0.join("anything.ExE"), &bytes)?;
        let expected = from_executable(&bytes)?;
        assert!(same_profile(
            &expected,
            Profile::for_directory(&temp.0)?.as_ref()
        ));
        assert!(same_profile(
            &expected,
            Profile::for_archive(temp.0.join("anything.WAR"))?.as_ref()
        ));
        // Different EXEs with the same extracted profile are not ambiguous.
        fs::write(
            temp.0.join("copy.exe"),
            fixture(0x300, 0x900000, b"20260920"),
        )?;
        assert_eq!(in_directory(&temp.0)?.unwrap().executables.len(), 2);
        fs::write(
            temp.0.join("other.exe"),
            fixture(0x300, 0x900000, b"20260921"),
        )?;
        assert!(in_directory(&temp.0).is_err());
        Ok(())
    }

    #[test]
    fn discovers_nested_executables_and_rejects_conflicting_profiles() -> Result<()> {
        let temp = Temp::new("nested-discovery")?;
        let nested = temp.0.join("解析素材&起動用ファイル").join("originals");
        fs::create_dir_all(&nested)?;
        fs::write(temp.0.join("SETUP.EXE"), b"unrelated launcher")?;
        fs::create_dir(temp.0.join("directory.exe"))?;
        let exe = nested.join("renamed.ExE");
        let bytes = fixture(0x400, 0x800000, b"20260920");
        fs::write(&exe, &bytes)?;
        let expected = from_executable(&bytes)?;
        assert!(same_profile(
            &expected,
            Profile::for_directory(&temp.0)?.as_ref()
        ));
        assert!(same_profile(
            &expected,
            Profile::for_archive(temp.0.join("anything.WAR"))?.as_ref()
        ));
        assert_eq!(in_directory(&temp.0)?.unwrap().executables, vec![exe]);
        fs::write(temp.0.join("copy.exe"), &bytes)?;
        assert_eq!(in_directory(&temp.0)?.unwrap().executables.len(), 2);
        fs::write(
            nested.join("conflict.exe"),
            fixture(0x300, 0x900000, b"20260921"),
        )?;
        assert!(
            in_directory(&temp.0)
                .err()
                .unwrap()
                .to_string()
                .contains("ambiguous")
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn executable_discovery_skips_directory_symlinks() -> Result<()> {
        use std::os::unix::fs::symlink;
        let temp = Temp::new("discovery-links")?;
        let outside = Temp::new("discovery-outside")?;
        let nested = temp.0.join("nested");
        fs::create_dir(&nested)?;
        let exe = temp.0.join("game.exe");
        fs::write(&exe, fixture(0x400, 0x800000, b"20260920"))?;
        fs::write(
            outside.0.join("conflict.exe"),
            fixture(0x300, 0x900000, b"20260921"),
        )?;
        symlink(&temp.0, nested.join("loop"))?;
        symlink(&outside.0, nested.join("outside.exe"))?;
        symlink(&exe, nested.join("copy.EXE"))?;
        symlink(temp.0.join("missing"), nested.join("broken.exe"))?;
        assert_eq!(
            in_directory(&temp.0)?.unwrap().executables,
            vec![exe, nested.join("copy.EXE")]
        );
        Ok(())
    }

    #[test]
    fn executable_discovery_limits_directory_depth() -> Result<()> {
        let temp = Temp::new("discovery-depth")?;
        let mut nested = temp.0.clone();
        for _ in 0..31 {
            nested.push("child");
        }
        fs::create_dir_all(&nested)?;
        assert!(fs::executable_paths(&temp.0)?.is_empty());
        fs::create_dir(nested.join("child"))?;
        assert!(
            fs::executable_paths(&temp.0)
                .unwrap_err()
                .to_string()
                .contains("nesting exceeds limit")
        );
        Ok(())
    }

    #[test]
    fn reconstructs_runtime_tree_and_bit_counter() {
        // A branch with leaves A and B, followed by the path bits A B A.
        let bits = "1001000001001000010010";
        let word = u32::from_str_radix(bits, 2).unwrap() << (32 - bits.len());
        let mut code = vec![0; 8192];
        code[0x12f0..0x12f4].copy_from_slice(&3u32.to_le_bytes());
        code[0x12f4..0x12f8].copy_from_slice(&word.to_le_bytes());
        let table = expand_decode(code).unwrap();
        assert_eq!(&table[0x13c0..0x13c3], b"ABA");
        assert_eq!(word_at(&table, 0x420).unwrap(), u32::from(b'A'));
        assert_eq!(word_at(&table, 0xc1c).unwrap(), u32::from(b'B'));
        assert_eq!(word_at(&table, 0x1018).unwrap(), 256);
        assert_eq!(word_at(&table, 0x101c).unwrap(), 10);
    }

    #[test]
    fn extra_crypt_program_checks_bytecode_and_pointer_bounds() {
        let mut code = vec![0; 512];
        code[..5].copy_from_slice(b"\xe9\xfb\x04\0\0");
        code[0x24..0x28].copy_from_slice(&128u32.to_le_bytes());
        let wrapper = b"\x81\x09\x02\x03\0\0\x81\x7d\x14\0\x02\0\0\x83\xe1\x7e\x83\xc9\x01\x33\xf1\x53\x89\xb0\0\x01\0\0";
        code[64..64 + wrapper.len()].copy_from_slice(wrapper);
        let program = b"\x3b\x03\x60\x3f\0\0\0\x10\x19\0\x01\0\0\x10\x18\x40\0\0\0\x71\x2a\x40\0\0\0\x82\x9b\x30\0\0\0\xd9\xdd\xff\xff\xff\xff";
        code[128..128 + program.len()].copy_from_slice(program);
        let key = std::array::from_fn(|i| i as u8);
        code[256..320].copy_from_slice(&key);
        assert_eq!(prefix_xor_program(&code).unwrap(), key);
        assert!(prefix_xor_program(&code[..319]).is_err());
        code[128] ^= 1;
        assert!(prefix_xor_program(&code).is_err());
        code[128] ^= 1;
        code[137..141].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(prefix_xor_program(&code).is_err());
    }

    #[test]
    fn rejects_unknown_executables_and_invalid_decoder_streams() {
        for size in [0, 64, 544_768, 18_333_696] {
            assert!(from_executable(&vec![0; size]).is_err());
        }
        assert!(expand_decode(vec![0; 8191]).is_err());
        assert!(expand_decode(vec![0; 8192]).is_err());
        let mut code = vec![0xff; 8192];
        code[0x12f0..0x12f4].copy_from_slice(&1u32.to_le_bytes());
        assert!(expand_decode(code).is_err());
    }

    #[test]
    fn unverified_executable_reports_pattern_failure_after_recovery_attempt() {
        let mut bytes = fixture(0x400, 0x800000, b"20260920");
        let at = matches(&bytes, ENGINE_PREFIX).next().unwrap() + ENGINE_PREFIX.len();
        bytes[at..at + 2].copy_from_slice(b"46");
        let at = matches(&bytes, KEY_PREFIX).next().unwrap();
        bytes[at] ^= 1;
        let error = from_executable(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("missing crypt key template"), "{message}");
        assert!(message.contains("unverified ShiinaRio v2.46"), "{message}");
    }

    #[test]
    #[ignore = "requires localized v2.48 game installation; set SHIINARIO_LOCALIZED_V248_EXE"]
    fn original_localized_v248_archives_decode() -> Result<()> {
        let exe = PathBuf::from(
            std::env::var_os("SHIINARIO_LOCALIZED_V248_EXE")
                .context("set SHIINARIO_LOCALIZED_V248_EXE")?,
        );
        let profile = from_executable(&fs::read(&exe)?)?;
        assert_eq!(profile.version, EngineVersion::V2_48);
        let project = crate::project::Project::open(exe.parent().unwrap())?;
        assert_eq!(project.config.version, EngineVersion::V2_48);
        for archive in &project.archives {
            assert!(same_profile(&archive.profile, &profile));
            for entry in &archive.entries {
                archive
                    .read(entry)
                    .with_context(|| format!("{}:{}", archive.path.display(), entry.name))?;
            }
            println!(
                "{}: {} entries",
                archive.path.display(),
                archive.entries.len()
            );
        }
        ensure!(
            !project.read(&project.config.startup)?.is_empty(),
            "empty startup scenario"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires original v2.48 game installation; set SHIINARIO_V248_EXE"]
    fn original_v248_archives_decode() -> Result<()> {
        original_archives_decode("SHIINARIO_V248_EXE", EngineVersion::V2_48)
    }

    #[test]
    #[ignore = "requires original v2.49 game installation; set SHIINARIO_V249_EXE"]
    fn original_v249_archives_decode() -> Result<()> {
        original_archives_decode("SHIINARIO_V249_EXE", EngineVersion::V2_49)
    }

    fn original_archives_decode(variable: &str, version: EngineVersion) -> Result<()> {
        use crate::Archive;
        let exe =
            PathBuf::from(std::env::var_os(variable).with_context(|| format!("set {variable}"))?);
        let profile = Arc::new(from_executable(&fs::read(&exe)?)?);
        assert_eq!(profile.version, version);
        if version == EngineVersion::V2_48 {
            let reference = crate::profile::Catalog::builtin()?.profile("Tanetsuke Mura")?;
            assert!(same_profile(&profile, &reference));
        }
        let mut directories = vec![exe.parent().unwrap().to_path_buf()];
        let mut count = 0;
        while let Some(directory) = directories.pop() {
            for entry in fs::read_dir(directory)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    directories.push(path);
                } else if path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("war"))
                {
                    let archive = Archive::open_with_profile(&path, profile.clone())?;
                    for entry in &archive.entries {
                        archive
                            .read(entry)
                            .with_context(|| format!("{}:{}", path.display(), entry.name))?;
                    }
                    println!("{}: {} entries", path.display(), archive.entries.len());
                    count += 1;
                }
            }
        }
        ensure!(count > 0, "no archives found");
        Ok(())
    }

    /// Local original-game regression; no proprietary binaries are checked in.
    /// Set SHIINARIO_WANA_EXE and SHIINARIO_RAN_EXE to the two original EXEs.
    #[test]
    #[ignore = "requires original game installations"]
    fn original_games_match_catalog_for_every_entry() -> Result<()> {
        use crate::{Archive, profile::Catalog};
        for (variable, title) in [
            ("SHIINARIO_WANA_EXE", "Wana ~Hakudaku Mamire no Houkago~"),
            ("SHIINARIO_RAN_EXE", "Ran→Sem"),
        ] {
            let exe = PathBuf::from(
                std::env::var_os(variable).with_context(|| format!("set {variable}"))?,
            );
            let bytes = fs::read(&exe)?;
            // Recover before touching the catalog: this path has no catalog dependency.
            let recovered = Arc::new(Profile::from_executable(&bytes)?);
            let reference = Catalog::builtin()?.profile(title)?;
            assert_eq!(recovered.version, reference.version);
            assert_eq!(recovered.entry_name_size, reference.entry_name_size);
            assert_eq!(recovered.key, reference.key);
            assert_eq!(recovered.helper_key, reference.helper_key);
            assert_eq!(recovered.image, reference.image);
            assert_eq!(recovered.region, reference.region);
            if recovered.version == EngineVersion::V2_47 {
                assert_eq!(recovered.decode, reference.decode);
            } else {
                assert!(recovered.decode.is_empty());
            }
            let directory = exe.parent().context("EXE has no directory")?;
            let mut archives = fs::read_dir(directory)?
                .map(|e| e.map(|e| e.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            archives.retain(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("war")));
            archives.sort();
            ensure!(!archives.is_empty(), "no original archives found");
            for path in archives {
                let actual = Archive::open_with_profile(&path, recovered.clone())?;
                let expected = Archive::open_with_profile(&path, reference.clone())?;
                assert_eq!(
                    serde_json::to_value(&actual.entries)?,
                    serde_json::to_value(&expected.entries)?
                );
                let mut hash = Sha256::new();
                let mut total = 0usize;
                for (entry, reference_entry) in actual.entries.iter().zip(&expected.entries) {
                    let data = actual.read(entry)?;
                    assert_eq!(
                        data,
                        expected.read(reference_entry)?,
                        "{}:{}",
                        path.display(),
                        entry.name
                    );
                    total += data.len();
                    hash.update(entry.name.as_bytes());
                    hash.update(&data);
                }
                println!(
                    "{}: {} entries, {} bytes, {}",
                    path.file_name().unwrap().to_string_lossy(),
                    actual.entries.len(),
                    total,
                    base16ct::lower::encode_string(&hash.finalize())
                );
            }
            // Renaming the EXE must not change selection, including icon lookup.
            let temp = Temp::new(variable)?;
            let mut patched = bytes.clone();
            let pe = word_at(&patched, 0x3c)? as usize;
            // A timestamp patch and overlay defeat both old build guards.
            patched[pe + 8..pe + 12].fill(0x5a);
            patched.extend_from_slice(b"unrelated overlay");
            assert!(same_profile(&recovered, &from_executable(&patched)?));
            let renamed = temp.0.join("renamed.EXE");
            fs::write(&renamed, &patched)?;
            fs::write(temp.0.join("SETUP.EXE"), b"unrelated")?;
            let detected = in_directory(&temp.0)?.context("renamed EXE was not recognized")?;
            assert_eq!(detected.executables, [renamed]);
            assert_eq!(Profile::for_directory(&temp.0)?.image, recovered.image);
            assert_eq!(
                Profile::for_archive(temp.0.join("renamed.WAR"))?.image,
                recovered.image
            );
            assert_eq!(
                crate::icon::from_game(&temp.0)?,
                crate::icon::from_executable(&bytes)?
            );
        }
        Ok(())
    }
}
