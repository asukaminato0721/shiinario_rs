//! Checked S25 frame decoder, including incremental shared rows.
// Based on GARbro ImageS25.cs, Copyright (C) 2015 morkt (MIT).
#[path = "image_legacy.rs"]
mod legacy;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::HashMap;
#[derive(Debug, Clone, Serialize)]
pub struct FrameInfo {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
    pub incremental: bool,
    #[serde(skip)]
    offset: usize,
}
#[derive(Debug, Clone)]
pub struct Frame {
    pub info: FrameInfo,
    pub rgba: Vec<u8>,
    /// Original RLE method for each pixel; compositing rounding depends on it.
    pub methods: Vec<u8>,
}
fn bytes(data: &[u8], p: usize, n: usize) -> Result<&[u8]> {
    data.get(p..p.checked_add(n).context("S25 offset overflow")?)
        .context("S25 truncated data")
}
fn word(data: &[u8], p: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(data, p, 4)?.try_into()?))
}
/// Convert S25 frame and row pointers between file offsets and VM addresses.
/// Validate the complete result before changing the supplied memory.
pub fn relocate(data: &mut [u8], base: u32, absolute: bool) -> Result<()> {
    ensure!(data.starts_with(b"S25\0"), "memory image is not S25");
    let count = word(data, 4)? as usize;
    ensure!(count <= 1_000_000, "S25 frame count exceeds cap");
    bytes(data, 8, count * 4)?;
    let relative = |value: u32| -> Result<u32> {
        if absolute {
            Ok(value)
        } else {
            value
                .checked_sub(base)
                .context("S25 pointer precedes allocation")
        }
    };
    let converted = |offset: u32| -> Result<u32> {
        if absolute {
            offset.checked_add(base).context("S25 pointer overflow")
        } else {
            Ok(offset)
        }
    };
    let mut updates = std::collections::BTreeMap::new();
    let mut rows = 0usize;
    for index in 0..count {
        let table = 8 + index * 4;
        let pointer = word(data, table)?;
        if pointer == 0 {
            continue;
        }
        let offset = relative(pointer)?;
        bytes(data, offset as usize, 20)?;
        updates.insert(table, converted(offset)?);
        let height = word(data, offset as usize + 4)? as usize;
        rows = rows.checked_add(height).context("S25 row count overflow")?;
        ensure!(rows <= 4_000_000, "S25 total row references exceed cap");
        bytes(data, offset as usize + 20, height * 4)?;
        for y in 0..height {
            let row = offset as usize + 20 + y * 4;
            let offset = relative(word(data, row)?)?;
            updates.insert(row, converted(offset)?);
        }
    }
    let mut result = data.to_vec();
    for (offset, value) in updates {
        result[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    frames(if absolute { data } else { &result })?;
    data.copy_from_slice(&result);
    Ok(())
}
/// Unpack incremental (`flags & 0x80000000`) S25 literal runs in place and
/// clear the incremental flag on each unpacked frame header.
/// Validate the complete result before changing the supplied memory.
pub fn unpack_incremental(data: &mut [u8]) -> Result<()> {
    ensure!(data.starts_with(b"S25\0"), "memory image is not S25");
    let all = frames(data)?;
    if !all.iter().any(|frame| frame.incremental) {
        return Ok(());
    }
    let mut visited_headers = std::collections::HashSet::new();
    let mut row_jobs: std::collections::BTreeMap<usize, (usize, usize)> =
        std::collections::BTreeMap::new();
    for frame in &all {
        if frame.incremental && visited_headers.insert(frame.offset) {
            let width = frame.width as usize;
            for y in 0..frame.height as usize {
                let pos = word(data, frame.offset + 20 + y * 4)? as usize;
                if pos != 0 {
                    let entry = row_jobs.entry(pos).or_insert((0, width));
                    entry.0 += 1;
                    entry.1 = entry.1.max(width);
                }
            }
        }
    }
    let mut result = data.to_vec();
    let mut total_work = 0usize;
    for (pos, (repeats, width)) in row_jobs {
        let len = u16::from_le_bytes(bytes(&result, pos, 2)?.try_into()?) as usize;
        let skip = pos & 1;
        ensure!(len >= skip, "S25 invalid row length");
        let row_start = pos
            .checked_add(2 + skip)
            .context("S25 row offset overflow")?;
        let row_len = len - skip;
        bytes(&result, row_start, row_len)?;
        unpack_row_in_place(
            &mut result[row_start..row_start + row_len],
            width,
            repeats,
            &mut total_work,
        )?;
    }
    for offset in visited_headers {
        let cleared = word(&result, offset + 16)? & !0x80000000;
        result[offset + 16..offset + 20].copy_from_slice(&cleared.to_le_bytes());
    }
    data.copy_from_slice(&result);
    Ok(())
}
pub fn frames(data: &[u8]) -> Result<Vec<FrameInfo>> {
    if !data.starts_with(b"S25\0") {
        return Ok(vec![legacy::info(data)?]);
    }
    ensure!(data.starts_with(b"S25\0"), "not an S25 image");
    let count = word(data, 4)? as usize;
    ensure!(count <= 1_000_000, "S25 frame count exceeds cap");
    bytes(data, 8, count * 4)?;
    let mut frames = Vec::new();
    let mut total_rows = 0u64;
    for index in 0..count {
        let offset = word(data, 8 + index * 4)? as usize;
        if offset == 0 {
            continue;
        }
        let width = word(data, offset)?;
        let height = word(data, offset + 4)?;
        ensure!(
            width <= 16384 && height <= 16384 && width as u64 * height as u64 <= 16_777_216,
            "S25 invalid dimensions {width}x{height}"
        );
        total_rows += height as u64;
        ensure!(
            total_rows <= 4_000_000,
            "S25 total row references exceed cap"
        );
        let f = FrameInfo {
            index,
            width,
            height,
            x: word(data, offset + 8)? as i32,
            y: word(data, offset + 12)? as i32,
            incremental: word(data, offset + 16)? & 0x80000000 != 0,
            offset,
        };
        bytes(data, offset + 20, height as usize * 4)?;
        frames.push(f);
    }
    Ok(frames)
}
pub fn decode(data: &[u8], index: usize) -> Result<Frame> {
    if !data.starts_with(b"S25\0") {
        return legacy::decode(data, index);
    }
    let all = frames(data)?;
    let info = all
        .iter()
        .find(|f| f.index == index)
        .context("S25 frame not present")?
        .clone();
    let mut counts = HashMap::new();
    if info.incremental {
        for f in &all {
            for y in 0..f.height as usize {
                *counts
                    .entry(word(data, f.offset + 20 + y * 4)? as usize)
                    .or_insert(0usize) += 1;
            }
        }
    }
    let mut rgba = vec![0; info.width as usize * info.height as usize * 4];
    let mut methods = vec![0; rgba.len() / 4];
    for y in 0..info.height as usize {
        let pos = word(data, info.offset + 20 + y * 4)? as usize;
        let len = u16::from_le_bytes(bytes(data, pos, 2)?.try_into()?) as usize;
        let skip = pos & 1;
        ensure!(len >= skip, "S25 invalid row length");
        let mut row = bytes(data, pos + 2 + skip, len - skip)?.to_vec();
        let repeats = if info.incremental { counts[&pos] } else { 0 };
        decode_row(
            &mut row,
            &mut rgba[y * info.width as usize * 4..(y + 1) * info.width as usize * 4],
            repeats,
            &mut methods[y * info.width as usize..(y + 1) * info.width as usize],
        )
        .with_context(|| format!("S25 frame {index} row {y}"))?;
    }
    Ok(Frame {
        info,
        rgba,
        methods,
    })
}
/// Original button hit testing uses the RLE method, not the decoded alpha.
/// In particular, an alpha-zero literal and a method-1 run are both hits.
pub fn hit_test(data: &[u8], index: usize, x: u32, y: u32) -> Result<bool> {
    if !data.starts_with(b"S25\0") {
        let frame = legacy::decode(data, index)?;
        return Ok(x < frame.info.width && y < frame.info.height);
    }
    let all = frames(data)?;
    let frame = all
        .iter()
        .find(|f| f.index == index)
        .context("S25 frame not present")?;
    if x >= frame.width || y >= frame.height {
        return Ok(false);
    }
    let pos = word(data, frame.offset + 20 + y as usize * 4)? as usize;
    if pos == 0 {
        return Ok(false);
    }
    let len = u16::from_le_bytes(bytes(data, pos, 2)?.try_into()?) as usize;
    let skip = pos & 1;
    ensure!(len >= skip, "S25 invalid row length");
    let row = bytes(data, pos + 2 + skip, len - skip)?;
    let (mut p, mut end) = (0usize, 0u32);
    loop {
        p += p & 1;
        let control = u16::from_le_bytes(bytes(row, p, 2)?.try_into()?);
        p += 2 + ((control >> 11) & 3) as usize;
        let mut count = u32::from(control & 0x7ff);
        if count == 0 {
            count = word(row, p)?;
            p += 4;
        }
        ensure!(count > 0, "S25 zero-length run");
        let method = control >> 13;
        let size = match method {
            2 => u64::from(count) * 3,
            3 => 3,
            4 => u64::from(count) * 4,
            5 => 4,
            _ => 0,
        };
        bytes(row, p, usize::try_from(size)?)?;
        end = end
            .checked_add(count)
            .context("S25 hit-test run overflow")?;
        if x < end {
            return Ok(method != 0);
        }
        p += usize::try_from(size)?;
    }
}
struct RunHeader {
    method: u16,
    count: usize,
    stride: usize,
    literal: bool,
    data_offset: usize,
    data_len: usize,
}
fn parse_run(row: &[u8], pos: usize, remaining: usize) -> Result<RunHeader> {
    let mut p = pos + (pos & 1);
    let control = u16::from_le_bytes(bytes(row, p, 2)?.try_into()?);
    p += 2;
    let method = control >> 13;
    p += ((control >> 11) & 3) as usize;
    let mut count = (control & 0x7ff) as usize;
    if count == 0 {
        count = word(row, p)? as usize;
        p += 4;
    }
    ensure!(count > 0, "S25 zero-length run");
    count = count.min(remaining);
    let stride = match method {
        2 | 3 => 3,
        4 | 5 => 4,
        0 | 1 | 6 | 7 => 0,
        _ => unreachable!(),
    };
    let literal = method == 2 || method == 4;
    let data_len = if literal { count * stride } else { stride };
    bytes(row, p, data_len)?;
    Ok(RunHeader {
        method,
        count,
        stride,
        literal,
        data_offset: p,
        data_len,
    })
}
fn unpack_row_in_place(
    row: &mut [u8],
    width: usize,
    repeat: usize,
    total_work: &mut usize,
) -> Result<()> {
    let (mut p, mut x) = (0usize, 0usize);
    while x < width {
        let run = parse_run(row, p, width - x)?;
        if run.literal && repeat > 0 {
            let work = repeat.saturating_mul(run.data_len);
            *total_work = total_work.saturating_add(work);
            ensure!(
                repeat <= 65536 && work <= 64 * 1024 * 1024 && *total_work <= 256 * 1024 * 1024,
                "S25 incremental work limit exceeded"
            );
            for _ in 0..repeat {
                for i in run.stride..run.data_len {
                    row[run.data_offset + i] = row[run.data_offset + i]
                        .wrapping_add(row[run.data_offset + i - run.stride]);
                }
            }
        }
        p = run.data_offset + run.data_len;
        x += run.count;
    }
    Ok(())
}
fn decode_row(row: &mut [u8], out: &mut [u8], repeat: usize, methods: &mut [u8]) -> Result<()> {
    let (mut p, mut x) = (0usize, 0usize);
    let width = out.len() / 4;
    while x < width {
        let run = parse_run(row, p, width - x)?;
        methods[x..x + run.count].fill(run.method as u8);
        if run.literal && repeat > 0 {
            // A row can be referenced many times; cap work on malformed inputs.
            ensure!(
                repeat <= 65536 && repeat.saturating_mul(run.data_len) <= 64 * 1024 * 1024,
                "S25 incremental work limit exceeded"
            );
            for _ in 0..repeat {
                for i in run.stride..run.data_len {
                    row[run.data_offset + i] = row[run.data_offset + i]
                        .wrapping_add(row[run.data_offset + i - run.stride]);
                }
            }
        }
        if run.stride > 0 {
            for i in 0..run.count {
                let src = run.data_offset + if run.literal { i * run.stride } else { 0 };
                let dst = (x + i) * 4;
                let bgr = src + if run.stride == 4 { 1 } else { 0 };
                out[dst..dst + 4].copy_from_slice(&[
                    row[bgr + 2],
                    row[bgr + 1],
                    row[bgr],
                    if run.stride == 4 { row[src] } else { 255 },
                ]);
            }
        }
        p = run.data_offset + run.data_len;
        x += run.count;
    }
    Ok(())
}
/// A raw S25 image entry. Row offsets still refer to the complete S25 file.
#[derive(Debug, Clone, Serialize)]
pub struct ImageEntry {
    pub name: String,
    pub index: usize,
    pub offset: usize,
    pub size: usize,
}
/// GARbro ArcS25 listing order and names, including shared image offsets.
pub fn entries(data: &[u8], basename: &str) -> Result<Vec<ImageEntry>> {
    ensure!(data.starts_with(b"S25\0"), "not an S25 archive");
    let count = word(data, 4)? as usize;
    ensure!(count > 0 && count <= 0xfffff, "invalid S25 entry count");
    bytes(data, 8, count * 4)?;
    let mut entries = Vec::new();
    for index in 0..count {
        let offset = word(data, 8 + index * 4)? as usize;
        if offset > 0 && offset <= data.len() {
            entries.push(ImageEntry {
                name: format!("{basename}@{index:04}"),
                index,
                offset,
                size: 0,
            });
        }
    }
    entries.sort_by_key(|entry| entry.offset);
    for i in 0..entries.len() {
        let end = entries.get(i + 1).map_or(data.len(), |entry| entry.offset);
        entries[i].size = end - entries[i].offset;
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relocation_round_trip_preserves_shared_frames_and_rejects_invalid_pointers() {
        let mut data = b"S25\0".to_vec();
        for word in [3u32, 20, 0, 20, 1, 1, 0, 0, 0, 44] {
            data.extend(word.to_le_bytes());
        }
        data.extend([5, 0, 1, 0x60, 3, 2, 1]);
        let original = data.clone();
        relocate(&mut data, 0x2000_0000, true).unwrap();
        assert_eq!(word(&data, 8).unwrap(), 0x2000_0014);
        assert_eq!(word(&data, 12).unwrap(), 0);
        assert_eq!(word(&data, 16).unwrap(), 0x2000_0014);
        assert_eq!(word(&data, 40).unwrap(), 0x2000_002c);
        let absolute = data.clone();
        relocate(&mut data, 0x2000_0000, false).unwrap();
        assert_eq!(data, original);
        assert_eq!(
            decode(&data, 0).unwrap().rgba,
            decode(&data, 2).unwrap().rgba
        );
        assert!(relocate(&mut data, u32::MAX, true).is_err());
        assert_eq!(data, original);
        data = absolute;
        data[8..12].copy_from_slice(&1u32.to_le_bytes());
        let invalid = data.clone();
        assert!(relocate(&mut data, 0x2000_0000, false).is_err());
        assert_eq!(data, invalid);
    }
    #[test]
    fn empty_glyph_frames_retain_their_index_and_origin() {
        let mut data = b"S25\0".to_vec();
        for word in [1u32, 12, 0, 0, 4, 9, 0] {
            data.extend(word.to_le_bytes());
        }
        let frame = decode(&data, 0).unwrap();
        assert_eq!(
            (frame.info.index, frame.info.width, frame.info.height),
            (0, 0, 0)
        );
        assert_eq!((frame.info.x, frame.info.y), (4, 9));
        assert!(frame.rgba.is_empty());
        assert!(frame.methods.is_empty());
        assert!(!hit_test(&data, 0, 0, 0).unwrap());
        assert!(frames(&data[..data.len() - 1]).is_err());
    }
    #[test]
    fn archive_entries_keep_frame_numbers_and_offset_order() {
        let mut data = b"S25\0".to_vec();
        for word in [5u32, 64, 0, 32, 32, 200] {
            data.extend(word.to_le_bytes());
        }
        data.resize(96, 0);
        let entries = entries(&data, "images").unwrap();
        assert_eq!(
            entries
                .iter()
                .map(|e| (e.name.as_str(), e.offset, e.size))
                .collect::<Vec<_>>(),
            [
                ("images@0002", 32, 0),
                ("images@0003", 32, 32),
                ("images@0000", 64, 32)
            ]
        );
        assert!(super::entries(&data[..20], "images").is_err());
    }
    #[test]
    fn hit_test_checks_row_bounds_and_rejects_zero_runs() {
        let mut data = b"S25\0".to_vec();
        for word in [1u32, 12, 1, 1, 0, 0, 0, 36] {
            data.extend(word.to_le_bytes());
        }
        data.extend([2, 0, 0, 0]);
        assert!(hit_test(&data, 0, 0, 0).is_err());
        assert!(!hit_test(&data, 0, 1, 0).unwrap());
        data[38..40].copy_from_slice(&[1, 0x80]);
        assert!(hit_test(&data, 0, 0, 0).is_err());
        data[32..36].fill(0);
        assert!(!hit_test(&data, 0, 0, 0).unwrap());
        data[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(hit_test(&data, 0, 0, 0).is_err());
    }
    #[test]
    fn colors_transparency_and_repeats() {
        let mut row = vec![2, 0x60, 1, 2, 3, 0, 1, 0xa0, 128, 4, 5, 6, 1, 0x20];
        let mut out = [0; 16];
        decode_row(&mut row, &mut out, 0, &mut [0; 4]).unwrap();
        assert_eq!(out, [3, 2, 1, 255, 3, 2, 1, 255, 6, 5, 4, 128, 0, 0, 0, 0]);
    }
    #[test]
    fn incremental_literal() {
        let mut row = vec![2, 0x40, 1, 2, 3, 4, 5, 6];
        let mut out = [0; 8];
        decode_row(&mut row, &mut out, 1, &mut [0; 2]).unwrap();
        assert_eq!(out, [3, 2, 1, 255, 9, 7, 5, 255]);
    }
    #[test]
    fn unpack_incremental_preserves_pixels_clears_flag_and_is_idempotent() {
        // Two frames: frame 0 and frame 1 share a literal BGR24 row (2 pixels).
        let mut data = b"S25\0".to_vec();
        // count=2, frame0 @ 16, frame1 @ 40
        for word in [
            2u32,
            16,
            40, // header + frame table
            2,
            1,
            0,
            0,
            0x8000_0000,
            64, // frame 0: 2x1 incremental, row @ 64
            2,
            1,
            0,
            0,
            0x8000_0000,
            64, // frame 1: 2x1 incremental, shared row @ 64
        ] {
            data.extend(word.to_le_bytes());
        }
        // row @ 64: len=8, control=0x4002 (method 2, count 2), delta pixels [1,2,3], [4,5,6]
        data.extend([8, 0, 2, 0x40, 1, 2, 3, 4, 5, 6]);
        let before0 = decode(&data, 0).unwrap().rgba;
        let before1 = decode(&data, 1).unwrap().rgba;
        unpack_incremental(&mut data).unwrap();
        assert_eq!(word(&data, 16 + 16).unwrap() & 0x8000_0000, 0);
        assert_eq!(word(&data, 40 + 16).unwrap() & 0x8000_0000, 0);
        assert_eq!(decode(&data, 0).unwrap().rgba, before0);
        assert_eq!(decode(&data, 1).unwrap().rgba, before1);
        let once = data.clone();
        unpack_incremental(&mut data).unwrap();
        assert_eq!(data, once);

        // Overwriting the literal BGR24 bytes directly now decodes verbatim (no prefix sum).
        data[68..74].copy_from_slice(&[10, 20, 30, 40, 50, 60]);
        assert_eq!(
            decode(&data, 0).unwrap().rgba,
            [30, 20, 10, 255, 60, 50, 40, 255]
        );
    }
    #[test]
    fn unpack_incremental_leaves_data_unchanged_on_error() {
        let mut data = b"S25\0".to_vec();
        for word in [1u32, 12, 2, 1, 0, 0, 0x8000_0000, 36] {
            data.extend(word.to_le_bytes());
        }
        // Truncated literal run for 2 pixels.
        data.extend([4, 0, 2, 0x40, 1, 2]);
        let original = data.clone();
        assert!(unpack_incremental(&mut data).is_err());
        assert_eq!(data, original);
    }
    #[test]
    fn malformed_rows() {
        assert!(decode_row(&mut [0, 0], &mut [0; 4], 0, &mut [0; 1]).is_err());
        assert!(frames(b"S25\0\xff\xff\xff\xff").is_err());
        assert!(decode_row(&mut [1, 0x80], &mut [0; 4], 0, &mut [0; 1]).is_err());
    }
}
