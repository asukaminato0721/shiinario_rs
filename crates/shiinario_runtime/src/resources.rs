//! Window-independent image slots and drawing buffers used by binary SCN.
use anyhow::{Context, Result, bail, ensure};
use shiinario_assets::{audio, image, project::Project};
use shiinario_scenario::{
    ImageAffine, ImageBlend, ImageDraw, MaskTransition, PlatformRequest, SharedMemory,
    SurfaceBlend, SurfaceCapture, SurfaceCopy, SurfaceStretch,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

mod effects;
mod frame_cache;
mod gdi;
mod graphics;
mod raw_image;
mod trig;

const LIMIT_MIB: usize = 1024;
const LIMIT: usize = LIMIT_MIB * 1024 * 1024;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
struct DrawingSurface {
    width: u32,
    height: u32,
    stride: usize,
    pixels: SharedMemory,
}
#[derive(Clone)]
pub struct Frame {
    pub x: i32,
    pub y: i32,
    pub surface: Surface,
    methods: Vec<u8>,
}
pub struct Sound {
    pub sample_rate: u32,
    pub channels: u8,
    pub samples: Vec<i16>,
}
pub struct AudioStream {
    pub sound: Sound,
    pub loop_start_frame: u64,
    /// First ov_read block after seeking to zero (at most 4096 PCM bytes).
    pub first_block_frames: usize,
    pub loop_range: Option<AudioLoopRange>,
    pub volume: StreamVolume,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioLoopRange {
    pub start: u64,
    pub end: u64,
    /// Zero repeats indefinitely. One plays the source once.
    pub repeats: u32,
}
/// Shared with the audio callback so volume changes preserve playback position.
pub struct StreamVolume {
    percent: AtomicU32,
    output_percent: AtomicU32,
}
impl Default for StreamVolume {
    fn default() -> Self {
        Self {
            percent: AtomicU32::new(100),
            output_percent: AtomicU32::new(100),
        }
    }
}
impl StreamVolume {
    // The original fade worker retains the signed overshoot when it stops
    // playback. Keep that value observable through opcode 06e3.
    pub(crate) fn set_fade_percent(&self, percent: u32) {
        self.percent.store(percent, Ordering::Relaxed);
        if percent <= 100 {
            self.output_percent.store(percent, Ordering::Relaxed);
        }
    }
    pub fn percent(&self) -> u32 {
        self.percent.load(Ordering::Relaxed)
    }
    pub(crate) fn output_percent(&self) -> u32 {
        self.output_percent.load(Ordering::Relaxed)
    }
    pub fn set_percent(&self, percent: u32) -> Result<()> {
        // The native setter stores the requested value before calling
        // DirectSound. Some games pass 200: keep it observable, but retain
        // the previous output level when it is outside the volume table.
        self.percent.store(percent, Ordering::Relaxed);
        if percent <= 100 {
            self.output_percent.store(percent, Ordering::Relaxed);
        }
        Ok(())
    }
    /// Original 101-entry table, verified by executing every valid index.
    pub fn attenuation(percent: u32) -> Result<i32> {
        ensure!(
            percent <= 100,
            "audio volume percentage out of bounds: {percent}"
        );
        Ok(if percent == 0 {
            -10000
        } else {
            (1000.0 * (f64::from(percent) / 100.0).log2()) as i32
        })
    }
}
enum Image {
    Encoded(Vec<u8>),
    Memory {
        memory: SharedMemory,
        address: u32,
    },
    Mutable {
        bytes_per_pixel: u32,
        frames: Vec<Surface>,
    },
}
impl Image {
    fn encoded_bytes(&self) -> Result<std::borrow::Cow<'_, [u8]>> {
        match self {
            Self::Encoded(bytes) => Ok(std::borrow::Cow::Borrowed(bytes)),
            Self::Memory { memory, address } => {
                let mut bytes = memory.read(0, memory.len())?;
                image::relocate(&mut bytes, *address, false)?;
                Ok(std::borrow::Cow::Owned(bytes))
            }
            Self::Mutable { .. } => bail!("image has no encoded data"),
        }
    }
    fn size(&self) -> usize {
        match self {
            Self::Encoded(bytes) => bytes.len(),
            Self::Memory { memory, .. } => memory.len(),
            Self::Mutable { frames, .. } => frames.iter().map(|frame| frame.rgba.len()).sum(),
        }
    }
}
enum FileBacking {
    Memory(Vec<u8>),
    Media(crate::media::MediaFile),
}
impl FileBacking {
    fn memory_len(&self) -> usize {
        match self {
            Self::Memory(bytes) => bytes.len(),
            Self::Media(_) => 0,
        }
    }
    fn len(&self) -> Result<u64> {
        match self {
            Self::Memory(bytes) => Ok(bytes.len() as u64),
            Self::Media(media) => media.len(),
        }
    }
}
struct OpenFile {
    name: String,
    backing: FileBacking,
    position: u64,
    access: u32,
}
/// Exact invalidated regions. Their bounding box can contain unfinished pixels.
#[derive(Default)]
struct DisplayDamage(Vec<[i32; 4]>);

/// Non-zero upper bound on addressable image slots for the active engine version.
#[derive(Clone, Copy)]
struct ImageSlotLimit(u32);
impl Default for ImageSlotLimit {
    fn default() -> Self {
        Self(256)
    }
}

#[derive(Default)]
pub struct Resources {
    image_slot_limit: ImageSlotLimit,
    decoded_frames: std::cell::RefCell<frame_cache::FrameCache>,
    media: crate::media::Media,
    gdi: gdi::Gdi,
    text_renderer: crate::text_render::TextRenderer,
    surfaces: BTreeMap<u32, DrawingSurface>,
    display: Option<Surface>,
    display_damage: DisplayDamage,
    text_damage: Vec<[i32; 4]>,
    images: BTreeMap<u32, Image>,
    raw_frames: BTreeMap<(u32, u32), raw_image::RawFrame>,
    image_origins: BTreeMap<(u32, u32), [i32; 2]>,
    sounds: BTreeMap<u32, Arc<Sound>>,
    streams: BTreeMap<u32, Arc<AudioStream>>,
    resident: usize,
    archives: Vec<String>,
    transient_files: BTreeMap<String, Vec<u8>>,
    deleted_files: std::collections::BTreeSet<String>,
    transient_directories: std::collections::BTreeSet<String>,
    files: BTreeMap<u32, OpenFile>,
}
impl Resources {
    /// Write into the existing allocation so SCN pointers retain their identity.
    pub(crate) fn write_movie_frame(
        &mut self,
        id: u32,
        rect: [i32; 4],
        frame: &Surface,
    ) -> Result<()> {
        let dst = self.surfaces.get(&id).context("missing movie surface")?;
        let [x, y, width, height] = rect.map(i64::from);
        if width == 0 || height == 0 {
            return Ok(());
        }
        ensure!(
            width > 0 && height > 0 && frame.width > 0 && frame.height > 0,
            "invalid movie frame dimensions"
        );
        ensure!(
            frame.rgba.len() == frame.width as usize * frame.height as usize * 4,
            "invalid movie frame buffer"
        );
        let mut pixels = dst.pixels.read(0, dst.pixels.len())?;
        for dy in y.max(0)..(y + height).min(i64::from(dst.height)) {
            let sy = ((dy - y) * i64::from(frame.height) / height) as usize;
            for dx in x.max(0)..(x + width).min(i64::from(dst.width)) {
                let sx = ((dx - x) * i64::from(frame.width) / width) as usize;
                let src = (sy * frame.width as usize + sx) * 4;
                let dest = dy as usize * dst.stride + dx as usize * 3;
                pixels[dest..dest + 3].copy_from_slice(&[
                    frame.rgba[src + 2],
                    frame.rgba[src + 1],
                    frame.rgba[src],
                ]);
            }
        }
        dst.pixels.write(0, &pixels)
    }
    pub(crate) fn present_movie(&mut self, stretch: &SurfaceStretch) -> Result<()> {
        self.stretch_surface(stretch)
    }
    pub(crate) fn surface_dimensions(&self, id: u32) -> Result<[i32; 2]> {
        let surface = self.surfaces.get(&id).context("missing movie surface")?;
        Ok([surface.width as i32, surface.height as i32])
    }
    /// The native pre-SCN initializer allocates Vram buffers (default two).
    pub fn for_project(project: &Project) -> Result<Self> {
        let count: i32 = project
            .config
            .values
            .get("vram")
            .map(|value| value.parse())
            .transpose()
            .context("invalid Vram configuration")?
            .unwrap_or(-1);
        ensure!(count >= -1, "invalid negative Vram configuration");
        let count = if count == -1 { 2 } else { count.max(1) };
        ensure!(count <= 256, "initial surface count exceeds 256");
        let mut resources = Self {
            image_slot_limit: ImageSlotLimit(project.config.version.max_image_slots()),
            ..Self::default()
        };
        resources.register_archive(&project.config.archive);
        for id in 0..count as u32 {
            resources.create_surface(
                id,
                project.config.viewport.width(),
                project.config.viewport.height(),
                0,
            )?;
        }
        resources.commit_display(project.config.viewport.rect());
        Ok(resources)
    }
    pub(crate) fn find_media(&mut self, project: &Project, name: &str) -> Result<Vec<u8>> {
        self.media.find(&project.root, name)
    }

    pub(crate) fn select_media(&mut self, root: &str) -> Result<()> {
        self.media.select(root)
    }

    pub fn asset_sizes(&self, project: &Project, name: &str) -> Result<[u32; 2]> {
        if let Some(media_file) = self.media.resolve(name)? {
            let size = media_file.len()?;
            return Ok([
                u32::try_from(size).context("media file exceeds 32-bit size")?,
                0,
            ]);
        }
        if let Some(bytes) = self
            .transient_files
            .get(&shiinario_assets::project::normalize(name)?)
        {
            return Ok([bytes.len() as u32, 0]);
        }
        if self
            .deleted_files
            .contains(&shiinario_assets::project::normalize(name)?)
        {
            project.sizes_in_archives(name, &self.archives)
        } else {
            project.sizes_with_archives(name, &self.archives)
        }
    }
    pub fn read_asset(&self, project: &Project, name: &str) -> Result<Vec<u8>> {
        if self.media.resolve(name)?.is_some() {
            return self.read_file_contents(project, name);
        }
        // SCN asset reads also load saves. Match asset_sizes: simulated writes
        // override disk files, which take precedence over registered archives.
        if let Some(bytes) = self
            .transient_files
            .get(&shiinario_assets::project::normalize(name)?)
        {
            return Ok(bytes.clone());
        }
        if !self
            .deleted_files
            .contains(&shiinario_assets::project::normalize(name)?)
            && let Some(bytes) = project.read_loose(name)?
        {
            return Ok(bytes);
        }
        project.read_with_archives(name, &self.archives)
    }
    pub fn read_file_contents(&self, project: &Project, name: &str) -> Result<Vec<u8>> {
        if let Some(media_file) = self.media.resolve(name)? {
            return media_file.read_all(LIMIT);
        }
        ensure!(
            !self
                .deleted_files
                .contains(&shiinario_assets::project::normalize(name)?),
            "file not found"
        );
        if let Some(bytes) = self
            .transient_files
            .get(&shiinario_assets::project::normalize(name)?)
        {
            return Ok(bytes.clone());
        }
        project.read_loose(name)?.context("file not found")
    }
    pub fn open_file(&mut self, project: &Project, name: &str, access: u32) -> Result<[u32; 4]> {
        ensure!(
            access & !0xc0000000 == 0 && access != 0,
            "unsupported file access {access:#x}"
        );
        ensure!(self.files.len() < 256, "too many open files");
        let (key, backing, length) = match self.media.resolve(name)? {
            Some(media_file) => {
                ensure!(access == 0x80000000, "media files are read-only");
                let size = media_file.len()?;
                let length = u32::try_from(size).context("media file exceeds 32-bit size")?;
                (name.to_owned(), FileBacking::Media(media_file), length)
            }
            None => {
                let key = shiinario_assets::project::normalize(name)?;
                let bytes = self.read_file_contents(project, name)?;
                let total: usize = self
                    .files
                    .values()
                    .map(|file| file.backing.memory_len())
                    .sum();
                ensure!(
                    bytes.len() <= 16 * 1024 * 1024 && total + bytes.len() <= 64 * 1024 * 1024,
                    "open files exceed memory cap"
                );
                let length = bytes.len() as u32;
                (key, FileBacking::Memory(bytes), length)
            }
        };
        let handle = (1..=256).find(|id| !self.files.contains_key(id)).unwrap();
        self.files.insert(
            handle,
            OpenFile {
                name: key,
                backing,
                position: 0,
                access,
            },
        );
        Ok([0, length, 0, handle])
    }
    pub fn close_file(&mut self, handle: u32) -> Result<()> {
        self.files.remove(&handle).context("invalid file handle")?;
        Ok(())
    }
    pub fn read_file(&mut self, handle: u32, length: u32) -> Result<Vec<u8>> {
        ensure!(length <= 16 * 1024 * 1024, "file read exceeds cap");
        let file = self.files.get_mut(&handle).context("invalid file handle")?;
        ensure!(
            file.access & 0x80000000 != 0,
            "file is not open for reading"
        );
        let bytes = match &file.backing {
            FileBacking::Memory(buf) => {
                let start = (file.position as usize).min(buf.len());
                let end = start.saturating_add(length as usize).min(buf.len());
                buf[start..end].to_vec()
            }
            FileBacking::Media(media_file) => {
                media_file.read_range(file.position, length as usize)?
            }
        };
        file.position += bytes.len() as u64;
        Ok(bytes)
    }
    pub fn seek_file(&mut self, handle: u32, distance: i32, origin: u32) -> Result<u32> {
        let file = self.files.get_mut(&handle).context("invalid file handle")?;
        let base = match origin {
            0 => 0u64,
            1 => file.position,
            2 => file.backing.len()?,
            _ => bail!("invalid file seek origin"),
        };
        let position = i64::try_from(base)
            .ok()
            .and_then(|b| b.checked_add(i64::from(distance)))
            .context("invalid file seek position")?;
        ensure!(
            (0..=u32::MAX as i64 - 1).contains(&position),
            "invalid file seek position"
        );
        file.position = position as u64;
        Ok(position as u32)
    }
    pub fn write_file_handle(
        &mut self,
        project: &Project,
        handle: u32,
        bytes: Vec<u8>,
        simulated: bool,
    ) -> Result<u32> {
        let file = self.files.get(&handle).context("invalid file handle")?;
        ensure!(
            file.access & 0x40000000 != 0,
            "file is not open for writing"
        );
        if bytes.is_empty() {
            return Ok(0);
        }
        let end = usize::try_from(file.position)
            .ok()
            .and_then(|pos| pos.checked_add(bytes.len()))
            .context("file size overflow")?;
        ensure!(end <= 16 * 1024 * 1024, "file write exceeds cap");
        let total: usize = self
            .files
            .iter()
            .filter(|(id, _)| **id != handle)
            .map(|(_, file)| file.backing.memory_len())
            .sum();
        let current_len = file.backing.memory_len();
        ensure!(
            total + end.max(current_len) <= 64 * 1024 * 1024,
            "open files exceed memory cap"
        );
        let FileBacking::Memory(existing) = &file.backing else {
            bail!("media files are read-only");
        };
        let mut contents = existing.clone();
        if contents.len() < end {
            contents.resize(end, 0);
        }
        let pos = file.position as usize;
        contents[pos..end].copy_from_slice(&bytes);
        let name = file.name.clone();
        self.write_file(project, &name, contents.clone(), simulated)?;
        let file = self.files.get_mut(&handle).unwrap();
        file.backing = FileBacking::Memory(contents);
        file.position = end as u64;
        Ok(bytes.len() as u32)
    }
    pub fn file_exists(&self, project: &Project, name: &str) -> Result<bool> {
        if let Some(exists) = self.media.exists(name)? {
            return Ok(exists);
        }
        if self
            .deleted_files
            .contains(&shiinario_assets::project::normalize(name)?)
        {
            return Ok(false);
        }
        Ok(self
            .transient_files
            .contains_key(&shiinario_assets::project::normalize(name)?)
            || self
                .transient_directories
                .contains(&shiinario_assets::project::normalize(name)?)
            || project.loose_path_exists(name)?)
    }
    pub fn create_directory(
        &mut self,
        project: &Project,
        name: &str,
        simulated: bool,
    ) -> Result<bool> {
        if !simulated {
            return project.create_directory(name);
        }
        let key = shiinario_assets::project::normalize(name)?;
        if self.file_exists(project, &key)? {
            return Ok(false);
        }
        if let Some((parent, _)) = key.rsplit_once('/')
            && !self.transient_directories.contains(parent)
            && !project.directory_exists(parent)?
        {
            return Ok(false);
        }
        ensure!(
            self.transient_directories.len() < 256,
            "too many transient directories"
        );
        self.deleted_files.remove(&key);
        Ok(self.transient_directories.insert(key))
    }
    pub fn delete_file(&mut self, project: &Project, name: &str, simulated: bool) -> Result<bool> {
        if !simulated {
            return project.delete_file(name, false);
        }
        if name
            .replace('\\', "/")
            .split('/')
            .all(|part| part.is_empty() || part == ".")
        {
            return Ok(false);
        }
        let key = shiinario_assets::project::normalize(name)?;
        if !self.file_exists(project, &key)?
            || self.transient_directories.contains(&key)
            || project.directory_exists(&key)?
        {
            return Ok(false);
        }
        if !self.transient_files.contains_key(&key) && !project.delete_file(name, true)? {
            return Ok(false);
        }
        self.transient_files.remove(&key);
        self.deleted_files.insert(key);
        Ok(true)
    }
    pub fn rename_file(
        &mut self,
        project: &Project,
        from: &str,
        to: &str,
        simulated: bool,
    ) -> Result<bool> {
        if !simulated {
            return project.rename_file(from, to, false);
        }
        let from_key = shiinario_assets::project::normalize(from)?;
        let to_key = shiinario_assets::project::normalize(to)?;
        let data = if let Some(bytes) = self.transient_files.remove(&from_key) {
            bytes
        } else if !self.deleted_files.contains(&from_key) {
            let Some(bytes) = project.read_loose(from)? else {
                return Ok(false);
            };
            bytes
        } else {
            return Ok(false);
        };
        self.deleted_files.insert(from_key);
        self.deleted_files.remove(&to_key);
        self.transient_files.insert(to_key, data);
        Ok(true)
    }
    pub fn write_file(
        &mut self,
        project: &Project,
        name: &str,
        bytes: Vec<u8>,
        simulated: bool,
    ) -> Result<()> {
        if simulated {
            let key = shiinario_assets::project::normalize(name)?;
            let total: usize = self
                .transient_files
                .iter()
                .filter(|(name, _)| **name != key)
                .map(|(_, bytes)| bytes.len())
                .sum();
            ensure!(
                total + bytes.len() <= 64 * 1024 * 1024,
                "transient files exceed 64 MiB"
            );
            self.deleted_files.remove(&key);
            self.transient_files.insert(key, bytes);
            Ok(())
        } else {
            project.write_file(name, &bytes)
        }
    }
    pub fn register_archive(&mut self, name: &str) {
        if !self
            .archives
            .iter()
            .any(|item| item.eq_ignore_ascii_case(name))
        {
            self.archives.push(name.to_owned());
        }
    }
    pub fn unregister_archive(&mut self, name: &str) {
        if let Some(index) = self
            .archives
            .iter()
            .position(|item| item.eq_ignore_ascii_case(name))
        {
            self.archives.remove(index);
        }
    }
    /// Original 432f00 invalidates each glyph's bounds (434060 -> 417560).
    /// Paint after that text scheduler invocation returns: a delayed character
    /// is visible before the next wait, while instant text finishes as a batch.
    /// Keep separate rectangles so wrapping cannot expose unfinished pixels
    /// between lines. The host font's raster bounds include shadow and edges.
    /// Return the union for the host's paint notification. Only the individual
    /// glyph rectangles are copied from the working DIB into the display.
    fn draw_bitmap_glyph(
        &mut self,
        surface_id: u32,
        position: [i32; 2],
        width: u32,
        height: u32,
        color: [u8; 3],
        pixels: &[u8],
    ) -> Result<()> {
        let Some(surface) = self.surfaces.get(&surface_id) else {
            return Ok(());
        };
        if width == 0 || height == 0 {
            return Ok(());
        }
        ensure!(
            pixels.len() == (width as usize) * (height as usize),
            "custom bitmap glyph buffer length mismatch"
        );
        let bpp = 3usize;
        let stride = surface.stride;
        let sw = surface.width as i32;
        let sh = surface.height as i32;
        let mut buf = surface.pixels.read(0, surface.pixels.len())?;
        let [px, py] = position;
        for gy in 0..height as i32 {
            let dy = py + gy;
            if dy >= 0 && dy < sh {
                for gx in 0..width as i32 {
                    let dx = px + gx;
                    if dx >= 0 && dx < sw {
                        let alpha =
                            u32::from(pixels[(gy as usize) * (width as usize) + (gx as usize)])
                                .min(64);
                        if alpha > 0 {
                            let at = (dy as usize) * stride + (dx as usize) * bpp;
                            let inv = 64 - alpha;
                            // Surface DIB stores BGR(X).
                            let src_bgr = [
                                u32::from(color[2]),
                                u32::from(color[1]),
                                u32::from(color[0]),
                            ];
                            for c in 0..3 {
                                let blended =
                                    (src_bgr[c] * alpha + u32::from(buf[at + c]) * inv + 32) / 64;
                                buf[at + c] = blended as u8;
                            }
                        }
                    }
                }
            }
        }
        surface.pixels.write(0, &buf)?;
        if surface_id == 0 {
            self.text_damage.push([
                px.max(0),
                py.max(0),
                (px + width as i32).min(sw),
                (py + height as i32).min(sh),
            ]);
        }
        Ok(())
    }

    pub(crate) fn commit_text_display(&mut self) -> Option<[i32; 4]> {
        let mut damage = std::mem::take(&mut self.text_damage);
        let mut invalidated: Option<[i32; 4]> = None;
        for rect in damage.drain(..) {
            self.commit_display(rect);
            let union = invalidated.get_or_insert(rect);
            union[0] = union[0].min(rect[0]);
            union[1] = union[1].min(rect[1]);
            union[2] = union[2].max(rect[2]);
            union[3] = union[3].max(rect[3]);
        }
        self.text_damage = damage;
        invalidated
    }
    /// Queue a Windows RECT without publishing the working pixels.
    /// Paint reads these pixels when the script dispatches window messages.
    pub(crate) fn invalidate_display(&mut self, rect: [i32; 4]) {
        let Some(surface) = self.surfaces.get(&0) else {
            return;
        };
        let [left, top, right, bottom] = rect;
        let rect = [
            left.clamp(0, surface.width as i32),
            top.clamp(0, surface.height as i32),
            right.clamp(0, surface.width as i32),
            bottom.clamp(0, surface.height as i32),
        ];
        let contains = |outer: &[i32; 4], inner: &[i32; 4]| {
            outer[0] <= inner[0]
                && outer[1] <= inner[1]
                && outer[2] >= inner[2]
                && outer[3] >= inner[3]
        };
        if rect[0] < rect[2]
            && rect[1] < rect[3]
            && !self.display_damage.0.iter().any(|old| contains(old, &rect))
        {
            self.display_damage.0.retain(|old| !contains(&rect, old));
            self.display_damage.0.push(rect);
        }
    }
    /// Subtract a validated rectangle from each queued damage rectangle.
    pub(crate) fn validate_display(&mut self, [left, top, right, bottom]: [i32; 4]) {
        if left >= right || top >= bottom {
            return;
        }
        self.display_damage.0 = self
            .display_damage
            .0
            .iter()
            .flat_map(|&[x0, y0, x1, y1]| {
                let [l, t, r, b] = [left.max(x0), top.max(y0), right.min(x1), bottom.min(y1)];
                if l >= r || t >= b {
                    return vec![[x0, y0, x1, y1]];
                }
                [
                    [x0, y0, x1, t],
                    [x0, b, x1, y1],
                    [x0, t, l, b],
                    [r, t, x1, b],
                ]
                .into_iter()
                .filter(|rect| rect[0] < rect[2] && rect[1] < rect[3])
                .collect()
            })
            .collect();
    }
    /// Publish queued regions at a native paint boundary. Keep holes unchanged.
    /// Return their union only for the host's redraw notification.
    pub(crate) fn paint_display(&mut self) -> Option<[i32; 4]> {
        let mut damage = std::mem::take(&mut self.display_damage.0);
        let mut invalidated: Option<[i32; 4]> = None;
        for rect in damage.drain(..) {
            self.commit_display(rect);
            let union = invalidated.get_or_insert(rect);
            union[0] = union[0].min(rect[0]);
            union[1] = union[1].min(rect[1]);
            union[2] = union[2].max(rect[2]);
            union[3] = union[3].max(rect[3]);
        }
        self.display_damage.0 = damage;
        invalidated
    }
    /// Copy a submitted Windows RECT into the retained display. Pixels outside
    /// the RECT can already contain an unfinished background/text composition.
    pub(crate) fn commit_display(&mut self, rect: [i32; 4]) {
        let Some(surface) = self.surfaces.get(&0) else {
            return;
        };
        let [left, top, right, bottom] = rect;
        let left = left.clamp(0, surface.width as i32) as usize;
        let right = right.clamp(0, surface.width as i32) as usize;
        let top = top.clamp(0, surface.height as i32) as usize;
        let bottom = bottom.clamp(0, surface.height as i32) as usize;
        if left >= right || top >= bottom {
            return;
        }
        if self.display.as_ref().is_none_or(|display| {
            display.width != surface.width || display.height != surface.height
        }) {
            let mut rgba = vec![0; surface.width as usize * surface.height as usize * 4];
            for pixel in rgba.as_chunks_mut::<4>().0 {
                pixel[3] = 255;
            }
            self.display = Some(Surface {
                width: surface.width,
                height: surface.height,
                rgba,
            });
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "ssse3")]
        unsafe fn bgr24_to_rgba32_ssse3(src: &[u8], dst: &mut [u8]) {
            use std::arch::x86_64::*;
            // Shuffle 4 packed BGR24 pixels (12 bytes) into 4 RGBA32 pixels with zero alpha,
            // then OR in 0xFF alpha in lane 3 of each pixel.
            let shuf = _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1);
            let alpha = _mm_set1_epi32(0xff00_0000u32 as i32);
            let pixels = dst.len() / 4;
            // Each 16-byte load reads 4 bytes past the 12-byte group, so stop when < 16 bytes remain.
            let simd_pixels = if src.len() >= 16 {
                ((src.len() - 4) / 12).min(pixels / 4) * 4
            } else {
                0
            };
            let mut s = 0usize;
            let mut d = 0usize;
            while d < simd_pixels * 4 {
                // SAFETY: `s + 16 <= src.len()` and `d + 16 <= dst.len()`.
                let v = unsafe { _mm_loadu_si128(src.as_ptr().add(s).cast()) };
                let out = _mm_or_si128(_mm_shuffle_epi8(v, shuf), alpha);
                unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(d).cast(), out) };
                s += 12;
                d += 16;
            }
            for (rgba, bgr) in dst[d..]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src[s..].as_chunks::<3>().0)
            {
                *rgba = [bgr[2], bgr[1], bgr[0], 255];
            }
        }

        let display = self.display.as_mut().unwrap();
        let stride = surface.width as usize * 4;
        let src_stride = surface.stride;
        #[cfg(target_arch = "x86_64")]
        let use_ssse3 = std::is_x86_feature_detected!("ssse3");
        surface.pixels.with_bytes(|bytes| {
            let slice = &bytes[top * src_stride..bottom * src_stride];
            for (y, row) in (top..bottom).zip(slice.chunks_exact(src_stride)) {
                let target = &mut display.rgba[y * stride + left * 4..y * stride + right * 4];
                let src = &row[left * 3..right * 3];
                #[cfg(target_arch = "x86_64")]
                if use_ssse3 {
                    // SAFETY: SSSE3 support checked once above; `target.len() == (src.len() / 3) * 4`.
                    unsafe { bgr24_to_rgba32_ssse3(src, target) };
                } else {
                    for (rgba, bgr) in target
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<3>().0)
                    {
                        *rgba = [bgr[2], bgr[1], bgr[0], 255];
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for (rgba, bgr) in target
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<3>().0)
                {
                    *rgba = [bgr[2], bgr[1], bgr[0], 255];
                }
            }
        });
    }
    pub fn display(&self) -> Option<&Surface> {
        self.display.as_ref()
    }
    /// Snapshot a working top-down BGR24 DIB, including unfinished drawing.
    pub fn surface(&self, id: u32) -> Option<Surface> {
        let surface = self.surfaces.get(&id)?;
        let bytes = surface.pixels.read(0, surface.pixels.len()).ok()?;
        let mut rgba = Vec::with_capacity(surface.width as usize * surface.height as usize * 4);
        for row in bytes.chunks_exact(surface.stride) {
            for bgr in row[..surface.width as usize * 3].as_chunks::<3>().0 {
                rgba.extend_from_slice(&[bgr[2], bgr[1], bgr[0], 255]);
            }
        }
        Some(Surface {
            width: surface.width,
            height: surface.height,
            rgba,
        })
    }
    pub fn surface_memory(&self, id: u32) -> Option<SharedMemory> {
        self.surfaces.get(&id).map(|surface| surface.pixels.clone())
    }
    pub fn sound(&self, id: u32) -> Option<&Sound> {
        self.sounds.get(&id).map(Arc::as_ref)
    }
    pub fn sound_buffer(&self, id: u32) -> Option<Arc<Sound>> {
        self.sounds.get(&id).cloned()
    }
    pub fn audio_stream(&self, handle: u32) -> Option<&Arc<AudioStream>> {
        self.streams.get(&handle)
    }
    pub fn release_audio_stream(&mut self, handle: u32) -> Result<()> {
        if handle != 0 {
            let stream = self
                .streams
                .remove(&handle)
                .context("unknown audio stream handle")?;
            self.resident -= stream.sound.samples.len() * 2;
        }
        Ok(())
    }
    /// Open a memory-backed OGV stream. PCM is decoded under the shared budget;
    /// the eventual audio host can consume it without access to VM memory.
    pub fn create_audio_stream(&mut self, data: &[u8], flags: u32) -> Result<u32> {
        ensure!(
            matches!(flags, 0x21 | 0x29),
            "unsupported audio stream flags {flags:#x}"
        );
        ensure!(data.starts_with(b"OGV\0"), "audio stream requires OGV");
        ensure!(self.streams.len() < 256, "audio stream slots exhausted");
        let length = u32::from_le_bytes(
            data.get(8..12)
                .context("truncated OGV length")?
                .try_into()?,
        ) as usize;
        let ogg = audio::ogg_stream(data)?;
        let loop_bytes = ogg
            .get(length..length + 4)
            .context("missing OGV loop metadata")?;
        let loop_start_ms = u32::from_le_bytes(loop_bytes.try_into()?);
        // The supplied installation has zero loop metadata. Nonzero trailers
        // require decoder support and independent seek-point validation.
        ensure!(
            loop_start_ms == 0,
            "nonzero OGV loop metadata is unresolved"
        );
        let retained = self.resident;
        let mut samples = Vec::new();
        let mut first_block_samples = 0;
        let info = audio::decode(&ogg[..length], |packet| {
            if samples.is_empty() {
                first_block_samples = packet.len().min(2048);
            }
            let bytes = samples
                .len()
                .checked_add(packet.len())
                .and_then(|n| n.checked_mul(2))
                .context("audio stream size overflow")?;
            ensure!(
                bytes <= LIMIT - retained,
                "drawing and audio resources exceed {LIMIT_MIB} MiB"
            );
            samples.extend_from_slice(packet);
            Ok(())
        })?;
        ensure!(
            matches!(info.channels, 1 | 2),
            "unsupported audio stream channels"
        );
        let handle = (1..=256)
            .map(|id| 0x7000_0000 + id)
            .find(|id| !self.streams.contains_key(id))
            .context("audio stream slots exhausted")?;
        self.resident += samples.len() * 2;
        self.streams.insert(
            handle,
            Arc::new(AudioStream {
                sound: Sound {
                    sample_rate: info.sample_rate,
                    channels: info.channels,
                    samples,
                },
                loop_start_frame: 0,
                first_block_frames: first_block_samples / usize::from(info.channels),
                loop_range: None,
                volume: StreamVolume::default(),
            }),
        );
        Ok(handle)
    }
    /// Decode only the requested frame. The caller owns the decoded pixels.
    pub fn frame(&self, id: u32, index: usize) -> Result<Frame> {
        let mut frame = Arc::unwrap_or_clone(self.decoded_frame(id, index)?);
        if let Some(&[x, y]) = self.image_origins.get(&(id, index as u32)) {
            frame.x = x;
            frame.y = y;
        }
        Ok(frame)
    }

    fn frame_key(&self, id: u32, index: usize) -> Option<frame_cache::Key> {
        let revision = match self.images.get(&id)? {
            Image::Encoded(_) => None,
            Image::Memory { memory, .. } => Some(memory.revision()),
            Image::Mutable { .. } => return None,
        };
        Some(frame_cache::Key {
            image: id,
            frame: index,
            revision,
        })
    }

    fn decoded_frame(&self, id: u32, index: usize) -> Result<Arc<Frame>> {
        let key = self.frame_key(id, index);
        if let Some(key) = key
            && let Some(frame) = self.decoded_frames.borrow_mut().get(key)
        {
            return Ok(frame);
        }
        let mut frame = match self.images.get(&id).context("image slot is not loaded")? {
            encoded @ (Image::Encoded(_) | Image::Memory { .. }) => {
                let frame = image::decode(&encoded.encoded_bytes()?, index)?;
                Frame {
                    x: frame.info.x,
                    y: frame.info.y,
                    methods: frame.methods,
                    surface: Surface {
                        width: frame.info.width,
                        height: frame.info.height,
                        rgba: frame.rgba,
                    },
                }
            }
            Image::Mutable {
                frames,
                bytes_per_pixel,
            } => {
                let surface = match self.raw_frames.get(&(id, index as u32)) {
                    Some(raw) if !raw.is_synced() => raw.surface()?,
                    _ => frames
                        .get(index)
                        .context("image frame out of bounds")?
                        .clone(),
                };
                Frame {
                    x: 0,
                    y: 0,
                    methods: vec![
                        if *bytes_per_pixel == 3 { 2 } else { 4 };
                        surface.rgba.len() / 4
                    ],
                    surface,
                }
            }
        };
        if !matches!(self.images.get(&id), Some(Image::Mutable { .. }))
            && let Some(raw) = self.raw_frames.get(&(id, index as u32))
        {
            frame.surface = raw.surface()?;
        }
        let frame = Arc::new(frame);
        if let Some(key) = key {
            self.decoded_frames.borrow_mut().insert(key, frame.clone());
        }
        Ok(frame)
    }
    pub fn resident_bytes(&self) -> usize {
        self.resident
    }
    pub fn image_bounds(&self, id: u32, index: u32) -> Result<[i32; 4]> {
        let (x, y, width, height) =
            match self.images.get(&id).context("image slot is not loaded")? {
                encoded @ (Image::Encoded(_) | Image::Memory { .. }) => {
                    let frames = image::frames(&encoded.encoded_bytes()?)?;
                    let info = frames
                        .iter()
                        .find(|f| f.index == index as usize)
                        .context("image frame not present")?;
                    (info.x, info.y, info.width, info.height)
                }
                Image::Mutable { frames, .. } => {
                    let surface = frames
                        .get(index as usize)
                        .context("image frame not present")?;
                    (0, 0, surface.width, surface.height)
                }
            };
        let [x, y] = self
            .image_origins
            .get(&(id, index))
            .copied()
            .unwrap_or([x, y]);
        Ok([
            x,
            y,
            x.wrapping_add(width as i32),
            y.wrapping_add(height as i32),
        ])
    }
    fn set_image_origin(&mut self, id: u32, frame: u32, position: [i32; 2]) -> Result<()> {
        ensure!(
            self.image_frame_exists(id, frame)?,
            "image frame not present"
        );
        match &self.images[&id] {
            Image::Memory { memory, address } => {
                let pointer =
                    u32::from_le_bytes(memory.read(8 + frame as usize * 4, 4)?.try_into().unwrap());
                let offset = pointer
                    .checked_sub(*address)
                    .context("image pointer precedes allocation")?
                    as usize;
                let bytes: Vec<u8> = position.into_iter().flat_map(i32::to_le_bytes).collect();
                memory.write(offset + 8, &bytes)?;
            }
            _ => {
                self.image_origins.insert((id, frame), position);
            }
        }
        Ok(())
    }
    fn image_frame_exists(&self, id: u32, index: u32) -> Result<bool> {
        if let Some(key) = self.frame_key(id, index as usize)
            && self.decoded_frames.borrow_mut().get(key).is_some()
        {
            return Ok(true);
        }
        match self.images.get(&id).context("image slot is not loaded")? {
            encoded @ (Image::Encoded(_) | Image::Memory { .. }) => {
                Ok(image::frames(&encoded.encoded_bytes()?)?
                    .iter()
                    .any(|frame| frame.index == index as usize))
            }
            Image::Mutable { frames, .. } => Ok((index as usize) < frames.len()),
        }
    }
    fn hit_test_images(&self, x: i32, y: i32, items: &[ImageDraw]) -> Result<u32> {
        // Highest layer and latest entry win. Unlike painting, the native hit
        // tester includes disabled items and the maximum layer sentinel.
        let mut ordered: Vec<_> = items.iter().rev().collect();
        ordered.sort_by_key(|item| std::cmp::Reverse(item.layer));
        for item in ordered {
            let present = match self.images.get(&item.image) {
                None => false,
                Some(encoded @ (Image::Encoded(_) | Image::Memory { .. })) => {
                    image::frames(&encoded.encoded_bytes()?)?
                        .iter()
                        .any(|f| f.index == item.frame as usize)
                }
                Some(Image::Mutable { frames, .. }) => (item.frame as usize) < frames.len(),
            };
            if !present {
                // The original aborts this search at a missing image/frame.
                return Ok(u32::MAX);
            }
            let [left, top, right, bottom] = self.image_bounds(item.image, item.frame)?;
            let left = left.wrapping_add(item.x);
            let top = top.wrapping_add(item.y);
            let right = right.wrapping_add(item.x);
            let bottom = bottom.wrapping_add(item.y);
            if x < left || x >= right || y < top || y >= bottom {
                continue;
            }
            let hit = match &self.images[&item.image] {
                encoded @ (Image::Encoded(_) | Image::Memory { .. }) => image::hit_test(
                    &encoded.encoded_bytes()?,
                    item.frame as usize,
                    x.wrapping_sub(left) as u32,
                    y.wrapping_sub(top) as u32,
                )?,
                Image::Mutable { .. } => true,
            };
            if hit {
                return Ok(item.extra[0]);
            }
        }
        Ok(u32::MAX)
    }
    fn draw_images(&mut self, id: u32, items: &[ImageDraw], clip: Option<[i32; 4]>) -> Result<()> {
        #[derive(Clone, Copy)]
        enum ImageDrawMode {
            Normal,
            Alpha { weight: i32 },
            Tint { weight: i32, bgr: [i32; 3] },
            Silhouette { weight: i32, bgr: [i32; 3] },
            Additive { weight: i32 },
        }
        #[inline(always)]
        fn scale_lut(value: i32, weight: i32) -> i32 {
            // The original scalar lookup table rounds to nearest,
            // with exact halves rounded down (4435f4).
            (value * weight + 127) >> 8
        }
        fn parse_mode(flags: u32, extra1: u32) -> Result<Option<ImageDrawMode>> {
            let mode = flags & 0x7000_0000;
            let low = flags & !0xf000_0000;
            let bgr = [
                (extra1 & 0xff) as i32,
                ((extra1 >> 8) & 0xff) as i32,
                ((extra1 >> 16) & 0xff) as i32,
            ];
            match mode {
                0x0000_0000 if low == 0 && extra1 == 0 => Ok(Some(ImageDrawMode::Normal)),
                0x4000_0000 if low <= 0x1ff && extra1 == 0 => {
                    if low == 0 {
                        Ok(None)
                    } else if low >= 256 {
                        Ok(Some(ImageDrawMode::Normal))
                    } else {
                        Ok(Some(ImageDrawMode::Alpha { weight: low as i32 }))
                    }
                }
                0x2000_0000 if low <= 0x1ff => {
                    if low == 0 {
                        Ok(Some(ImageDrawMode::Normal))
                    } else {
                        Ok(Some(ImageDrawMode::Tint {
                            weight: low.min(256) as i32,
                            bgr,
                        }))
                    }
                }
                0x6000_0000 if low <= 0x1ff => {
                    if low == 0 {
                        Ok(None)
                    } else {
                        Ok(Some(ImageDrawMode::Silhouette {
                            weight: low.min(256) as i32,
                            bgr,
                        }))
                    }
                }
                0x1000_0000 if low <= 0x1ff && extra1 == 0 => {
                    if low == 0 {
                        Ok(None)
                    } else {
                        Ok(Some(ImageDrawMode::Additive { weight: low as i32 }))
                    }
                }
                _ => bail!("unsupported image drawing flags or extra operands"),
            }
        }

        let destination = self
            .surfaces
            .get(&id)
            .context("drawing surface is not allocated")?;
        let dst_width = destination.width;
        let dst_height = destination.height;
        let dst_stride = destination.stride;
        let dst_pixels = destination.pixels.clone();
        let [clip_left, clip_top, clip_right, clip_bottom] = clip
            .unwrap_or([0, 0, dst_width as i32, dst_height as i32])
            .map(i64::from);
        let mut ordered: Vec<_> = items
            .iter()
            .filter(|item| item.flags & 0x8000_0000 != 0 && item.layer != u32::MAX)
            .collect();
        ordered.sort_by_key(|item| item.layer);
        enum DrawSource<'a> {
            Decoded(Arc<Frame>),
            Mutable { surface: &'a Surface, opaque: bool },
        }
        impl DrawSource<'_> {
            fn surface(&self) -> &Surface {
                match self {
                    Self::Decoded(frame) => &frame.surface,
                    Self::Mutable { surface, .. } => surface,
                }
            }
            fn default_origin(&self) -> [i32; 2] {
                match self {
                    Self::Decoded(frame) => [frame.x, frame.y],
                    Self::Mutable { .. } => [0, 0],
                }
            }
        }

        // Validate and resolve all items up front so a malformed later item cannot partially draw.
        let mut resolved = Vec::with_capacity(ordered.len());
        for item in ordered {
            if let Some(mode) = parse_mode(item.flags, item.extra[1])?
                && self.image_frame_exists(item.image, item.frame)?
            {
                let source = match self.images.get(&item.image) {
                    Some(Image::Mutable {
                        frames,
                        bytes_per_pixel,
                    }) if self
                        .raw_frames
                        .get(&(item.image, item.frame))
                        .is_none_or(raw_image::RawFrame::is_synced) =>
                    {
                        let surface = frames
                            .get(item.frame as usize)
                            .context("image frame out of bounds")?;
                        DrawSource::Mutable {
                            surface,
                            opaque: *bytes_per_pixel == 3,
                        }
                    }
                    _ => DrawSource::Decoded(self.decoded_frame(item.image, item.frame as usize)?),
                };
                let [origin_x, origin_y] = self
                    .image_origins
                    .get(&(item.image, item.frame))
                    .copied()
                    .unwrap_or_else(|| source.default_origin());
                let left = i64::from(item.x) + i64::from(origin_x);
                let top = i64::from(item.y) + i64::from(origin_y);
                resolved.push((source, mode, left, top));
            }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "ssse3")]
        unsafe fn draw_rgba_normal_opaque_ssse3(src: &[u8], dst: &mut [u8]) {
            use std::arch::x86_64::*;
            // Pack 4 RGBA32 pixels (16 bytes) into 4 BGR24 pixels (12 bytes) in lanes 0..12.
            let shuf = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
            // Unaligned 16-byte store writes 4 slack bytes past the 12-byte group, so stop while >= 16 dst bytes remain.
            let simd_pixels = if dst.len() >= 16 {
                ((dst.len() - 4) / 12).min(src.len() / 16) * 4
            } else {
                0
            };
            let mut s = 0usize;
            let mut d = 0usize;
            while s < simd_pixels * 4 {
                // SAFETY: `s + 16 <= src.len()` and `d + 16 <= dst.len()`.
                let v = unsafe { _mm_loadu_si128(src.as_ptr().add(s).cast()) };
                let out = _mm_shuffle_epi8(v, shuf);
                unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(d).cast(), out) };
                s += 16;
                d += 12;
            }
            for (rgba, out) in src[s..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[d..].as_chunks_mut::<3>().0)
            {
                *out = [rgba[2], rgba[1], rgba[0]];
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "ssse3")]
        unsafe fn draw_rgba_normal_alpha_ssse3(src: &[u8], dst: &mut [u8]) {
            use std::arch::x86_64::*;
            let shuf = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
            let ff = _mm_set1_epi8(-1);
            let zero = _mm_setzero_si128();
            let simd_pixels = (src.len() / 16).min(dst.len() / 12) * 4;
            let mut s = 0usize;
            let mut d = 0usize;
            while s < simd_pixels * 4 {
                // SAFETY: `s + 16 <= src.len()` and `d + 12 <= dst.len()`.
                let v = unsafe { _mm_loadu_si128(src.as_ptr().add(s).cast()) };
                let alpha_zero_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) & 0x8888;
                if alpha_zero_mask == 0x8888 {
                    // All 4 pixels completely transparent: skip all 4 at once.
                } else {
                    let alpha_full_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, ff)) & 0x8888;
                    if alpha_full_mask == 0x8888 {
                        // All 4 pixels completely opaque: exact 8 + 4 byte write without touching bytes 12..15.
                        let out = _mm_shuffle_epi8(v, shuf);
                        let lo = _mm_cvtsi128_si64(out) as u64;
                        let hi = _mm_cvtsi128_si32(_mm_srli_si128::<8>(out)) as u32;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                lo.to_le_bytes().as_ptr(),
                                dst.as_mut_ptr().add(d),
                                8,
                            );
                            std::ptr::copy_nonoverlapping(
                                hi.to_le_bytes().as_ptr(),
                                dst.as_mut_ptr().add(d + 8),
                                4,
                            );
                        }
                    } else {
                        for (rgba, out) in src[s..s + 16]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(dst[d..d + 12].as_chunks_mut::<3>().0)
                        {
                            let a = i32::from(rgba[3]);
                            if a == 255 {
                                *out = [rgba[2], rgba[1], rgba[0]];
                            } else if a != 0 {
                                let b = i32::from(out[0]);
                                let g = i32::from(out[1]);
                                let r = i32::from(out[2]);
                                out[0] = (b + (((i32::from(rgba[2]) - b) * a) >> 8)) as u8;
                                out[1] = (g + (((i32::from(rgba[1]) - g) * a) >> 8)) as u8;
                                out[2] = (r + (((i32::from(rgba[0]) - r) * a) >> 8)) as u8;
                            }
                        }
                    }
                }
                s += 16;
                d += 12;
            }
            for (rgba, out) in src[s..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[d..].as_chunks_mut::<3>().0)
            {
                let a = i32::from(rgba[3]);
                if a == 255 {
                    *out = [rgba[2], rgba[1], rgba[0]];
                } else if a != 0 {
                    let b = i32::from(out[0]);
                    let g = i32::from(out[1]);
                    let r = i32::from(out[2]);
                    out[0] = (b + (((i32::from(rgba[2]) - b) * a) >> 8)) as u8;
                    out[1] = (g + (((i32::from(rgba[1]) - g) * a) >> 8)) as u8;
                    out[2] = (r + (((i32::from(rgba[0]) - r) * a) >> 8)) as u8;
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        let use_ssse3 = std::is_x86_feature_detected!("ssse3");
        dst_pixels.with_bytes_mut(|pixels| {
            for (source, mode, left, top) in resolved {
                let surface = source.surface();
                let frame_width = surface.width as usize;
                let right = (left + i64::from(surface.width)).min(i64::from(dst_width));
                let bottom = (top + i64::from(surface.height)).min(i64::from(dst_height));
                let y0 = top.max(0).max(clip_top);
                let y1 = bottom.min(clip_bottom);
                let x0 = left.max(0).max(clip_left);
                let x1 = right.min(clip_right);
                if y0 < y1 && x0 < x1 {
                    let span = (x1 - x0) as usize;
                    let src_x0 = (x0 - left) as usize;
                    let dst_x0 = x0 as usize * 3;
                    match source {
                        DrawSource::Mutable {
                            surface,
                            opaque: true,
                        } => match mode {
                            ImageDrawMode::Normal => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    #[cfg(target_arch = "x86_64")]
                                    if use_ssse3 {
                                        // SAFETY: SSSE3 support checked once above.
                                        unsafe { draw_rgba_normal_opaque_ssse3(src_rgba, dst_bgr) };
                                    } else {
                                        for (rgba, dst) in src_rgba
                                            .as_chunks::<4>()
                                            .0
                                            .iter()
                                            .zip(dst_bgr.as_chunks_mut::<3>().0)
                                        {
                                            *dst = [rgba[2], rgba[1], rgba[0]];
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        *dst = [rgba[2], rgba[1], rgba[0]];
                                    }
                                }
                            }
                            ImageDrawMode::Alpha { weight } => {
                                let inv = 256 - weight;
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        dst[0] = (scale_lut(i32::from(rgba[2]), weight)
                                            + scale_lut(i32::from(dst[0]), inv))
                                            as u8;
                                        dst[1] = (scale_lut(i32::from(rgba[1]), weight)
                                            + scale_lut(i32::from(dst[1]), inv))
                                            as u8;
                                        dst[2] = (scale_lut(i32::from(rgba[0]), weight)
                                            + scale_lut(i32::from(dst[2]), inv))
                                            as u8;
                                    }
                                }
                            }
                            ImageDrawMode::Tint { weight, bgr } => {
                                let inv = 256 - weight;
                                let tint_b = scale_lut(bgr[0], weight);
                                let tint_g = scale_lut(bgr[1], weight);
                                let tint_r = scale_lut(bgr[2], weight);
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        *dst = [
                                            (scale_lut(i32::from(rgba[2]), inv) + tint_b) as u8,
                                            (scale_lut(i32::from(rgba[1]), inv) + tint_g) as u8,
                                            (scale_lut(i32::from(rgba[0]), inv) + tint_r) as u8,
                                        ];
                                    }
                                }
                            }
                            ImageDrawMode::Silhouette { weight, bgr } => {
                                let inv = 256 - weight;
                                let sil_b = scale_lut(bgr[0], weight);
                                let sil_g = scale_lut(bgr[1], weight);
                                let sil_r = scale_lut(bgr[2], weight);
                                for y in y0..y1 {
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for dst in dst_bgr.as_chunks_mut::<3>().0 {
                                        dst[0] = (scale_lut(i32::from(dst[0]), inv) + sil_b) as u8;
                                        dst[1] = (scale_lut(i32::from(dst[1]), inv) + sil_g) as u8;
                                        dst[2] = (scale_lut(i32::from(dst[2]), inv) + sil_r) as u8;
                                    }
                                }
                            }
                            ImageDrawMode::Additive { weight } => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        dst[0] = (i32::from(dst[0])
                                            + scale_lut(i32::from(rgba[2]), weight))
                                        .min(255)
                                            as u8;
                                        dst[1] = (i32::from(dst[1])
                                            + scale_lut(i32::from(rgba[1]), weight))
                                        .min(255)
                                            as u8;
                                        dst[2] = (i32::from(dst[2])
                                            + scale_lut(i32::from(rgba[0]), weight))
                                        .min(255)
                                            as u8;
                                    }
                                }
                            }
                        },
                        DrawSource::Mutable {
                            surface,
                            opaque: false,
                        } => match mode {
                            ImageDrawMode::Normal => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    #[cfg(target_arch = "x86_64")]
                                    if use_ssse3 {
                                        // SAFETY: SSSE3 support checked once above.
                                        unsafe { draw_rgba_normal_alpha_ssse3(src_rgba, dst_bgr) };
                                    } else {
                                        for (rgba, dst) in src_rgba
                                            .as_chunks::<4>()
                                            .0
                                            .iter()
                                            .zip(dst_bgr.as_chunks_mut::<3>().0)
                                        {
                                            let a = i32::from(rgba[3]);
                                            if a == 255 {
                                                *dst = [rgba[2], rgba[1], rgba[0]];
                                            } else if a != 0 {
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((i32::from(rgba[2]) - b) * a) >> 8))
                                                    as u8;
                                                dst[1] = (g + (((i32::from(rgba[1]) - g) * a) >> 8))
                                                    as u8;
                                                dst[2] = (r + (((i32::from(rgba[0]) - r) * a) >> 8))
                                                    as u8;
                                            }
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        let a = i32::from(rgba[3]);
                                        if a == 255 {
                                            *dst = [rgba[2], rgba[1], rgba[0]];
                                        } else if a != 0 {
                                            let b = i32::from(dst[0]);
                                            let g = i32::from(dst[1]);
                                            let r = i32::from(dst[2]);
                                            dst[0] =
                                                (b + (((i32::from(rgba[2]) - b) * a) >> 8)) as u8;
                                            dst[1] =
                                                (g + (((i32::from(rgba[1]) - g) * a) >> 8)) as u8;
                                            dst[2] =
                                                (r + (((i32::from(rgba[0]) - r) * a) >> 8)) as u8;
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Alpha { weight } => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        let raw_a = i32::from(rgba[3]);
                                        if raw_a != 0 {
                                            let a = scale_lut(raw_a, weight);
                                            if a != 0 {
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((i32::from(rgba[2]) - b) * a) >> 8))
                                                    as u8;
                                                dst[1] = (g + (((i32::from(rgba[1]) - g) * a) >> 8))
                                                    as u8;
                                                dst[2] = (r + (((i32::from(rgba[0]) - r) * a) >> 8))
                                                    as u8;
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Tint { weight, bgr } => {
                                let inv = 256 - weight;
                                let tint_b = scale_lut(bgr[0], weight);
                                let tint_g = scale_lut(bgr[1], weight);
                                let tint_r = scale_lut(bgr[2], weight);
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        let a = i32::from(rgba[3]);
                                        if a != 0 {
                                            let tb = scale_lut(i32::from(rgba[2]), inv) + tint_b;
                                            let tg = scale_lut(i32::from(rgba[1]), inv) + tint_g;
                                            let tr = scale_lut(i32::from(rgba[0]), inv) + tint_r;
                                            if a == 255 {
                                                *dst = [tb as u8, tg as u8, tr as u8];
                                            } else {
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((tb - b) * a) >> 8)) as u8;
                                                dst[1] = (g + (((tg - g) * a) >> 8)) as u8;
                                                dst[2] = (r + (((tr - r) * a) >> 8)) as u8;
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Silhouette { weight, bgr } => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        let raw_a = i32::from(rgba[3]);
                                        if raw_a != 0 {
                                            let a = scale_lut(raw_a, weight);
                                            if a != 0 {
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((bgr[0] - b) * a) >> 8)) as u8;
                                                dst[1] = (g + (((bgr[1] - g) * a) >> 8)) as u8;
                                                dst[2] = (r + (((bgr[2] - r) * a) >> 8)) as u8;
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Additive { weight } => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let src_rgba = &surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for (rgba, dst) in src_rgba
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        let a = i32::from(rgba[3]);
                                        if a != 0 {
                                            let sb = scale_lut(i32::from(rgba[2]), weight);
                                            let sg = scale_lut(i32::from(rgba[1]), weight);
                                            let sr = scale_lut(i32::from(rgba[0]), weight);
                                            dst[0] = (i32::from(dst[0]) + ((sb * a) >> 8)).min(255)
                                                as u8;
                                            dst[1] = (i32::from(dst[1]) + ((sg * a) >> 8)).min(255)
                                                as u8;
                                            dst[2] = (i32::from(dst[2]) + ((sr * a) >> 8)).min(255)
                                                as u8;
                                        }
                                    }
                                }
                            }
                        },
                        DrawSource::Decoded(frame) => match mode {
                            ImageDrawMode::Normal => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let methods = &frame.methods[src_row..src_row + span];
                                    let src_rgba =
                                        &frame.surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for ((&method, rgba), dst) in methods
                                        .iter()
                                        .zip(src_rgba.as_chunks::<4>().0)
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        if matches!(method, 2..=5) {
                                            let a = i32::from(rgba[3]);
                                            if method <= 3 || (a == 255 && method != 5) {
                                                *dst = [rgba[2], rgba[1], rgba[0]];
                                            } else if a != 0 {
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((i32::from(rgba[2]) - b) * a) >> 8))
                                                    as u8;
                                                dst[1] = (g + (((i32::from(rgba[1]) - g) * a) >> 8))
                                                    as u8;
                                                dst[2] = (r + (((i32::from(rgba[0]) - r) * a) >> 8))
                                                    as u8;
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Alpha { weight } => {
                                let inv = 256 - weight;
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let methods = &frame.methods[src_row..src_row + span];
                                    let src_rgba =
                                        &frame.surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for ((&method, rgba), dst) in methods
                                        .iter()
                                        .zip(src_rgba.as_chunks::<4>().0)
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        if matches!(method, 2..=5) {
                                            if method <= 3 {
                                                dst[0] = (scale_lut(i32::from(rgba[2]), weight)
                                                    + scale_lut(i32::from(dst[0]), inv))
                                                    as u8;
                                                dst[1] = (scale_lut(i32::from(rgba[1]), weight)
                                                    + scale_lut(i32::from(dst[1]), inv))
                                                    as u8;
                                                dst[2] = (scale_lut(i32::from(rgba[0]), weight)
                                                    + scale_lut(i32::from(dst[2]), inv))
                                                    as u8;
                                            } else {
                                                let raw_a = i32::from(rgba[3]);
                                                if raw_a != 0 {
                                                    let a = scale_lut(raw_a, weight);
                                                    if a != 0 {
                                                        let b = i32::from(dst[0]);
                                                        let g = i32::from(dst[1]);
                                                        let r = i32::from(dst[2]);
                                                        dst[0] = (b
                                                            + (((i32::from(rgba[2]) - b) * a) >> 8))
                                                            as u8;
                                                        dst[1] = (g
                                                            + (((i32::from(rgba[1]) - g) * a) >> 8))
                                                            as u8;
                                                        dst[2] = (r
                                                            + (((i32::from(rgba[0]) - r) * a) >> 8))
                                                            as u8;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Tint { weight, bgr } => {
                                let inv = 256 - weight;
                                let tint_b = scale_lut(bgr[0], weight);
                                let tint_g = scale_lut(bgr[1], weight);
                                let tint_r = scale_lut(bgr[2], weight);
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let methods = &frame.methods[src_row..src_row + span];
                                    let src_rgba =
                                        &frame.surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for ((&method, rgba), dst) in methods
                                        .iter()
                                        .zip(src_rgba.as_chunks::<4>().0)
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        if matches!(method, 2..=5) {
                                            let a = i32::from(rgba[3]);
                                            if method <= 3 || (a == 255 && method != 5) {
                                                *dst = [
                                                    (scale_lut(i32::from(rgba[2]), inv) + tint_b)
                                                        as u8,
                                                    (scale_lut(i32::from(rgba[1]), inv) + tint_g)
                                                        as u8,
                                                    (scale_lut(i32::from(rgba[0]), inv) + tint_r)
                                                        as u8,
                                                ];
                                            } else if a != 0 {
                                                let tb =
                                                    scale_lut(i32::from(rgba[2]), inv) + tint_b;
                                                let tg =
                                                    scale_lut(i32::from(rgba[1]), inv) + tint_g;
                                                let tr =
                                                    scale_lut(i32::from(rgba[0]), inv) + tint_r;
                                                let b = i32::from(dst[0]);
                                                let g = i32::from(dst[1]);
                                                let r = i32::from(dst[2]);
                                                dst[0] = (b + (((tb - b) * a) >> 8)) as u8;
                                                dst[1] = (g + (((tg - g) * a) >> 8)) as u8;
                                                dst[2] = (r + (((tr - r) * a) >> 8)) as u8;
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Silhouette { weight, bgr } => {
                                let inv = 256 - weight;
                                let sil_b = scale_lut(bgr[0], weight);
                                let sil_g = scale_lut(bgr[1], weight);
                                let sil_r = scale_lut(bgr[2], weight);
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let methods = &frame.methods[src_row..src_row + span];
                                    let src_rgba =
                                        &frame.surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for ((&method, rgba), dst) in methods
                                        .iter()
                                        .zip(src_rgba.as_chunks::<4>().0)
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        if matches!(method, 2..=5) {
                                            if method <= 3 {
                                                dst[0] = (scale_lut(i32::from(dst[0]), inv) + sil_b)
                                                    as u8;
                                                dst[1] = (scale_lut(i32::from(dst[1]), inv) + sil_g)
                                                    as u8;
                                                dst[2] = (scale_lut(i32::from(dst[2]), inv) + sil_r)
                                                    as u8;
                                            } else {
                                                let raw_a = i32::from(rgba[3]);
                                                if raw_a != 0 {
                                                    let a = scale_lut(raw_a, weight);
                                                    if a != 0 {
                                                        let b = i32::from(dst[0]);
                                                        let g = i32::from(dst[1]);
                                                        let r = i32::from(dst[2]);
                                                        dst[0] =
                                                            (b + (((bgr[0] - b) * a) >> 8)) as u8;
                                                        dst[1] =
                                                            (g + (((bgr[1] - g) * a) >> 8)) as u8;
                                                        dst[2] =
                                                            (r + (((bgr[2] - r) * a) >> 8)) as u8;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            ImageDrawMode::Additive { weight } => {
                                for y in y0..y1 {
                                    let src_row = (y - top) as usize * frame_width + src_x0;
                                    let dst_row = y as usize * dst_stride + dst_x0;
                                    let methods = &frame.methods[src_row..src_row + span];
                                    let src_rgba =
                                        &frame.surface.rgba[src_row * 4..(src_row + span) * 4];
                                    let dst_bgr = &mut pixels[dst_row..dst_row + span * 3];
                                    for ((&method, rgba), dst) in methods
                                        .iter()
                                        .zip(src_rgba.as_chunks::<4>().0)
                                        .zip(dst_bgr.as_chunks_mut::<3>().0)
                                    {
                                        if matches!(method, 2..=5) {
                                            if method <= 3 {
                                                dst[0] = (i32::from(dst[0])
                                                    + scale_lut(i32::from(rgba[2]), weight))
                                                .min(255)
                                                    as u8;
                                                dst[1] = (i32::from(dst[1])
                                                    + scale_lut(i32::from(rgba[1]), weight))
                                                .min(255)
                                                    as u8;
                                                dst[2] = (i32::from(dst[2])
                                                    + scale_lut(i32::from(rgba[0]), weight))
                                                .min(255)
                                                    as u8;
                                            } else {
                                                let a = i32::from(rgba[3]);
                                                if a != 0 {
                                                    let sb = scale_lut(i32::from(rgba[2]), weight);
                                                    let sg = scale_lut(i32::from(rgba[1]), weight);
                                                    let sr = scale_lut(i32::from(rgba[0]), weight);
                                                    dst[0] = (i32::from(dst[0]) + ((sb * a) >> 8))
                                                        .min(255)
                                                        as u8;
                                                    dst[1] = (i32::from(dst[1]) + ((sg * a) >> 8))
                                                        .min(255)
                                                        as u8;
                                                    dst[2] = (i32::from(dst[2]) + ((sr * a) >> 8))
                                                        .min(255)
                                                        as u8;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    }
                }
            }
        });
        Ok(())
    }
    fn mask_transition(&mut self, transition: &MaskTransition) -> Result<()> {
        let flags = transition.flags;
        let weight = flags & 0x3fff_ffff;
        ensure!(
            weight <= 512,
            "unsupported mask transition mode or weight {flags:#x}"
        );
        let destination = self
            .surfaces
            .get(&transition.destination)
            .context("mask transition destination is not allocated")?;
        // 437af0 advances packed BGR triples for width * height pixels;
        // it does not skip row padding even when the stride has padding.
        let length = destination.width as usize * destination.height as usize * 3;
        let read = |id: u32| -> Result<Vec<u8>> {
            self.surfaces
                .get(&id)
                .context("mask transition source is not allocated")?
                .pixels
                .read(0, length)
        };
        let first = read(transition.first)?;
        let second = transition.second.map(read).transpose()?;
        let mask = read(transition.mask)?;
        let mut result = vec![0; length];
        let threshold = 256u32.wrapping_sub(weight);
        for (index, pixel) in result.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let offset = index * 3;
            let blue = mask[offset] ^ if flags & 0x8000_0000 != 0 { 255 } else { 0 };
            if flags & 0x4000_0000 == 0 {
                // Scalar 437af0 doubles the progress only for the inverted
                // black-fallback path; two-source transitions use it directly.
                let progress = if second.is_none() && flags & 0x8000_0000 != 0 {
                    weight * 2
                } else {
                    weight
                };
                let alpha = (i32::from(blue) + progress as i32 - 256).clamp(0, 256) as u32;
                for channel in 0..3 {
                    let other = second
                        .as_ref()
                        .map_or(0, |s| u32::from(s[offset + channel]));
                    pixel[channel] = ((u32::from(first[offset + channel]) * alpha
                        + other * (256 - alpha))
                        >> 8) as u8;
                }
            } else if u32::from(blue) >= threshold {
                pixel.copy_from_slice(&first[offset..offset + 3]);
            } else if let Some(second) = &second {
                pixel.copy_from_slice(&second[offset..offset + 3]);
            }
        }
        destination.pixels.write(0, &result)
    }
    fn copy_surface(&mut self, copy: &SurfaceCopy) -> Result<()> {
        let destination = self
            .surfaces
            .get(&copy.destination.id)
            .context("copy destination is not allocated")?;
        let [width, height] = copy.size;
        ensure!(width >= 0 && height >= 0, "negative copy dimensions");
        let right = copy
            .destination
            .x
            .checked_add(width)
            .context("copy rectangle overflow")?;
        let bottom = copy
            .destination
            .y
            .checked_add(height)
            .context("copy rectangle overflow")?;
        let left = copy.destination.x.max(0).min(destination.width as i32);
        let top = copy.destination.y.max(0).min(destination.height as i32);
        let right = right.max(0).min(destination.width as i32);
        let bottom = bottom.max(0).min(destination.height as i32);
        if right <= left || bottom <= top {
            return Ok(());
        }
        let source = self
            .surfaces
            .get(&copy.source.id)
            .context("copy source is not allocated")?;
        let width = (right - left) as usize;
        let height = (bottom - top) as usize;
        let sx = i64::from(copy.source.x) + i64::from(left) - i64::from(copy.destination.x);
        let sy = i64::from(copy.source.y) + i64::from(top) - i64::from(copy.destination.y);
        ensure!(
            sx >= 0
                && sy >= 0
                && sx + width as i64 <= i64::from(source.width)
                && sy + height as i64 <= i64::from(source.height),
            "copy source rectangle outside surface"
        );
        // Native 417900 calls memmove separately for each row, top to bottom.
        // A downward overlapping copy therefore reads rows written earlier.
        let row_bytes = width * 3;
        let sx = sx as usize;
        let sy = sy as usize;
        let left = left as usize;
        let top = top as usize;
        if source.pixels.same_region(&destination.pixels) {
            let stride = destination.stride;
            destination.pixels.with_bytes_mut(|buf| {
                for row in 0..height {
                    let src_off = (sy + row) * stride + sx * 3;
                    let dst_off = (top + row) * stride + left * 3;
                    buf.copy_within(src_off..src_off + row_bytes, dst_off);
                }
            });
        } else {
            let src_stride = source.stride;
            let dst_stride = destination.stride;
            source.pixels.with_bytes(|src_buf| {
                destination.pixels.with_bytes_mut(|dst_buf| {
                    for row in 0..height {
                        let src_off = (sy + row) * src_stride + sx * 3;
                        let dst_off = (top + row) * dst_stride + left * 3;
                        dst_buf[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&src_buf[src_off..src_off + row_bytes]);
                    }
                });
            });
        }
        Ok(())
    }
    fn blend_surfaces(&mut self, blend: &SurfaceBlend) -> Result<()> {
        let destination = self
            .surfaces
            .get(&blend.destination.id)
            .context("blend destination is not allocated")?;
        let [width, height] = blend.size;
        ensure!(width >= 0 && height >= 0, "negative blend dimensions");
        let [a, b] = blend.weights;
        ensure!(a <= 65535 && b <= 65535, "unsupported blend weights");
        let right = blend
            .destination
            .x
            .checked_add(width)
            .context("blend rectangle overflow")?;
        let bottom = blend
            .destination
            .y
            .checked_add(height)
            .context("blend rectangle overflow")?;
        let left = blend.destination.x.max(0).min(destination.width as i32);
        let top = blend.destination.y.max(0).min(destination.height as i32);
        let right = right.max(0).min(destination.width as i32);
        let bottom = bottom.max(0).min(destination.height as i32);
        if right <= left || bottom <= top {
            return Ok(());
        }
        let width = (right - left) as usize;
        let height = (bottom - top) as usize;
        let mut sources = Vec::with_capacity(2);
        for point in &blend.sources {
            let source = self
                .surfaces
                .get(&point.id)
                .context("blend source is not allocated")?;
            // The native helper uses the destination's row stride for all inputs.
            ensure!(
                source.stride == destination.stride,
                "unsupported differing blend strides"
            );
            let x = i64::from(point.x) + i64::from(left) - i64::from(blend.destination.x);
            let y = i64::from(point.y) + i64::from(top) - i64::from(blend.destination.y);
            ensure!(
                x >= 0
                    && y >= 0
                    && x + width as i64 <= i64::from(source.width)
                    && y + height as i64 <= i64::from(source.height),
                "blend source rectangle outside surface"
            );
            ensure!(
                point.id != blend.destination.id || (x == i64::from(left) && y == i64::from(top)),
                "unsupported overlapping blend rectangles"
            );
            sources.push((source, x as usize, y as usize));
        }
        let total = a + b;
        if total == 0 {
            return Ok(());
        }
        let bias = (total - 1) / 2;
        let lut_a: [u8; 256] = std::array::from_fn(|x| ((x as u32 * a + bias) / total) as u8);
        let lut_b: [u8; 256] = std::array::from_fn(|y| ((y as u32 * b + bias) / total) as u8);
        let (s0, s0_x, s0_y) = sources[0];
        let (s1, s1_x, s1_y) = sources[1];
        let stride = destination.stride;
        let row_bytes = width * 3;
        let dst_x = left as usize;
        let dst_y = top as usize;
        let alias0 = s0.pixels.same_region(&destination.pixels);
        let alias1 = s1.pixels.same_region(&destination.pixels);
        match (alias0, alias1) {
            (true, true) => {
                let lut_both: [u8; 256] = std::array::from_fn(|v| lut_a[v].wrapping_add(lut_b[v]));
                destination.pixels.with_bytes_mut(|dst| {
                    for row in 0..height {
                        let off = (dst_y + row) * stride + dst_x * 3;
                        for byte in &mut dst[off..off + row_bytes] {
                            *byte = lut_both[usize::from(*byte)];
                        }
                    }
                });
            }
            (true, false) => {
                s1.pixels.with_bytes(|second| {
                    destination.pixels.with_bytes_mut(|dst| {
                        for row in 0..height {
                            let d_off = (dst_y + row) * stride + dst_x * 3;
                            let s1_off = (s1_y + row) * stride + s1_x * 3;
                            for (d, &y) in dst[d_off..d_off + row_bytes]
                                .iter_mut()
                                .zip(&second[s1_off..s1_off + row_bytes])
                            {
                                *d = lut_a[usize::from(*d)].wrapping_add(lut_b[usize::from(y)]);
                            }
                        }
                    });
                });
            }
            (false, true) => {
                s0.pixels.with_bytes(|first| {
                    destination.pixels.with_bytes_mut(|dst| {
                        for row in 0..height {
                            let d_off = (dst_y + row) * stride + dst_x * 3;
                            let s0_off = (s0_y + row) * stride + s0_x * 3;
                            for (d, &x) in dst[d_off..d_off + row_bytes]
                                .iter_mut()
                                .zip(&first[s0_off..s0_off + row_bytes])
                            {
                                *d = lut_a[usize::from(x)].wrapping_add(lut_b[usize::from(*d)]);
                            }
                        }
                    });
                });
            }
            (false, false) if s0.pixels.same_region(&s1.pixels) => {
                s0.pixels.with_bytes(|src| {
                    destination.pixels.with_bytes_mut(|dst| {
                        for row in 0..height {
                            let d_off = (dst_y + row) * stride + dst_x * 3;
                            let s0_off = (s0_y + row) * stride + s0_x * 3;
                            let s1_off = (s1_y + row) * stride + s1_x * 3;
                            for ((d, &x), &y) in dst[d_off..d_off + row_bytes]
                                .iter_mut()
                                .zip(&src[s0_off..s0_off + row_bytes])
                                .zip(&src[s1_off..s1_off + row_bytes])
                            {
                                *d = lut_a[usize::from(x)].wrapping_add(lut_b[usize::from(y)]);
                            }
                        }
                    });
                });
            }
            (false, false) => {
                s0.pixels.with_bytes(|first| {
                    s1.pixels.with_bytes(|second| {
                        destination.pixels.with_bytes_mut(|dst| {
                            for row in 0..height {
                                let d_off = (dst_y + row) * stride + dst_x * 3;
                                let s0_off = (s0_y + row) * stride + s0_x * 3;
                                let s1_off = (s1_y + row) * stride + s1_x * 3;
                                for ((d, &x), &y) in dst[d_off..d_off + row_bytes]
                                    .iter_mut()
                                    .zip(&first[s0_off..s0_off + row_bytes])
                                    .zip(&second[s1_off..s1_off + row_bytes])
                                {
                                    *d = lut_a[usize::from(x)].wrapping_add(lut_b[usize::from(y)]);
                                }
                            }
                        });
                    });
                });
            }
        }
        Ok(())
    }
    fn fill_surface(
        &mut self,
        id: u32,
        [x, y, width, height]: [i32; 4],
        color: [u8; 3],
    ) -> Result<()> {
        let surface = self
            .surfaces
            .get_mut(&id)
            .context("drawing surface is not allocated")?;
        // The x86 handler computes signed right/bottom with wrapping addition,
        // clips to the DIB, then GDI fills with exclusive right/bottom edges.
        let left = x.max(0).min(surface.width as i32) as usize;
        let top = y.max(0).min(surface.height as i32) as usize;
        let right = x.wrapping_add(width).max(0).min(surface.width as i32) as usize;
        let bottom = y.wrapping_add(height).max(0).min(surface.height as i32) as usize;
        if right <= left || bottom <= top {
            return Ok(());
        }
        let row_bytes: Vec<u8> = [color[2], color[1], color[0]].repeat(right - left);
        for row in top..bottom {
            surface
                .pixels
                .write(row * surface.stride + left * 3, &row_bytes)?;
        }
        Ok(())
    }
    fn draw_image_into_image(
        &mut self,
        destination: [u32; 2],
        position: [i32; 2],
        source: [u32; 2],
    ) -> Result<()> {
        // Decode before borrowing the destination, including self-copies.
        let frame = self.frame(source[0], source[1] as usize)?;
        let Some(Image::Mutable { frames, .. }) = self.images.get_mut(&destination[0]) else {
            anyhow::bail!("image drawing destination must be mutable");
        };
        let dst = frames
            .get_mut(destination[1] as usize)
            .context("missing destination frame")?;
        let left = i64::from(position[0]) + i64::from(frame.x);
        let top = i64::from(position[1]) + i64::from(frame.y);
        for y in top.max(0)..(top + i64::from(frame.surface.height)).min(i64::from(dst.height)) {
            for x in left.max(0)..(left + i64::from(frame.surface.width)).min(i64::from(dst.width))
            {
                let src =
                    ((y - top) as usize * frame.surface.width as usize + (x - left) as usize) * 4;
                let method = frame.methods[src / 4];
                if !matches!(method, 2..=5) {
                    continue;
                }
                let write = (y as usize * dst.width as usize + x as usize) * 4;
                let mut source: [u8; 4] = frame.surface.rgba[src..src + 4].try_into().unwrap();
                if method <= 3 {
                    source[3] = 255;
                }
                let target = dst.rgba[write..write + 4].try_into().unwrap();
                dst.rgba[write..write + 4].copy_from_slice(&graphics::compose_rgba(source, target));
            }
        }
        Ok(())
    }
    fn capture_surface(&mut self, capture: &SurfaceCapture) -> Result<()> {
        let [width, height] = capture.size.map(i64::from);
        ensure!(
            [width, height].iter().all(|v| (0..=16384).contains(v)),
            "invalid capture dimensions"
        );
        let src = self
            .surfaces
            .get(&capture.source.id)
            .context("missing capture source")?;
        let Some(Image::Mutable { frames, .. }) = self.images.get_mut(&capture.image) else {
            anyhow::bail!("capture destination must be a mutable image");
        };
        let dst = frames
            .get_mut(capture.frame as usize)
            .context("missing capture frame")?;
        let source = src.pixels.read(0, src.pixels.len())?;
        let [dx, dy] = capture.destination.map(i64::from);
        let sx = i64::from(capture.source.x);
        let sy = i64::from(capture.source.y);
        for y in 0.max(-dy).max(-sy)
            ..height
                .min(i64::from(dst.height) - dy)
                .min(i64::from(src.height) - sy)
        {
            for x in 0.max(-dx).max(-sx)
                ..width
                    .min(i64::from(dst.width) - dx)
                    .min(i64::from(src.width) - sx)
            {
                let read = (sy + y) as usize * src.stride + (sx + x) as usize * 3;
                let write = ((dy + y) as usize * dst.width as usize + (dx + x) as usize) * 4;
                dst.rgba[write..write + 4].copy_from_slice(&[
                    source[read + 2],
                    source[read + 1],
                    source[read],
                    255,
                ]);
            }
        }
        Ok(())
    }

    fn stretch_surface(&mut self, stretch: &SurfaceStretch) -> Result<()> {
        ensure!(
            stretch.mode == 0xcc0020
                || stretch.mode == 0x0100_0000
                || stretch.mode & 0x80000000 != 0,
            "unsupported stretch raster operation {:#x}",
            stretch.mode
        );
        let [dw, dh] = stretch.destination_size.map(i64::from);
        let [sw, sh] = stretch.source_size.map(i64::from);
        ensure!(
            [dw, dh, sw, sh].iter().all(|v| (0..=16384).contains(v)),
            "mirrored or oversized stretch rectangle"
        );
        if dw == 0 || dh == 0 || sw == 0 || sh == 0 {
            return Ok(());
        }
        let dst = self
            .surfaces
            .get(&stretch.destination.id)
            .context("missing stretch destination")?;
        let src = self
            .surfaces
            .get(&stretch.source.id)
            .context("missing stretch source")?;
        let source = src.pixels.read(0, src.pixels.len())?;
        let mut pixels = dst.pixels.read(0, dst.pixels.len())?;
        let dx = i64::from(stretch.destination.x);
        let dy = i64::from(stretch.destination.y);
        for y in dy.max(0)..(dy + dh).min(i64::from(dst.height)) {
            let sy = i64::from(stretch.source.y) + (y - dy) * sh / dh;
            if sy < 0 || sy >= i64::from(src.height) {
                continue;
            }
            for x in dx.max(0)..(dx + dw).min(i64::from(dst.width)) {
                let sx = i64::from(stretch.source.x) + (x - dx) * sw / dw;
                if sx < 0 || sx >= i64::from(src.width) {
                    continue;
                }
                let read = sy as usize * src.stride + sx as usize * 3;
                let write = y as usize * dst.stride + x as usize * 3;
                pixels[write..write + 3].copy_from_slice(&source[read..read + 3]);
            }
        }
        dst.pixels.write(0, &pixels)
    }

    pub fn create_surface(&mut self, id: u32, width: u32, height: u32, flags: u32) -> Result<()> {
        ensure!(
            id < 256 && width > 0 && height > 0 && width <= 16384 && height <= 16384,
            "invalid drawing surface dimensions or slot"
        );
        // DirectDraw memory placement flags select the same portable, CPU-accessible
        // surface. Presentation uploads this storage through the native renderer.
        ensure!(
            matches!(flags, 0 | 0x80000000 | 0xc0000000),
            "unresolved surface allocation flags {flags:#x}"
        );
        let stride = (width as usize * 3 + 3) & !3;
        let size = stride * height as usize;
        let old = self
            .surfaces
            .get(&id)
            .map_or(0, |surface| surface.pixels.len());
        let resident = self.resident - old + size;
        ensure!(
            resident <= LIMIT,
            "drawing resources exceed {LIMIT_MIB} MiB"
        );
        let pixels = SharedMemory::zeroed(size)?;
        self.gdi.forget_surface(id);
        self.surfaces.insert(
            id,
            DrawingSurface {
                width,
                height,
                stride,
                pixels,
            },
        );
        self.resident = resident;
        Ok(())
    }
    fn release_image(&mut self, id: u32) -> Result<()> {
        ensure!(
            id <= self.image_slot_limit.0,
            "image release slot out of bounds"
        );
        self.decoded_frames.get_mut().remove(id);
        if let Some(image) = self.images.remove(&id) {
            self.resident -= image.size();
        }
        self.image_origins.retain(|&(slot, _), _| slot != id);
        Ok(())
    }
    fn release_surface(&mut self, id: u32) -> Result<()> {
        ensure!(id < 256, "surface release slot out of bounds");
        self.gdi.forget_surface(id);
        if let Some(surface) = self.surfaces.remove(&id) {
            self.resident -= surface.pixels.len();
        }
        Ok(())
    }
    fn clear_surface(&self, id: u32) -> Result<()> {
        let surface = self
            .surfaces
            .get(&id)
            .context("clear surface is not allocated")?;
        surface.pixels.with_bytes_mut(|bytes| bytes.fill(0));
        Ok(())
    }
    fn load_image(&mut self, id: u32, data: Vec<u8>) -> Result<()> {
        ensure!(id < self.image_slot_limit.0, "image slot out of bounds");
        image::frames(&data)?;
        let old = self.images.get(&id).map_or(0, Image::size);
        let resident = self.resident - old + data.len();
        ensure!(
            resident <= LIMIT,
            "drawing resources exceed {LIMIT_MIB} MiB"
        );
        self.decoded_frames.get_mut().remove(id);
        self.images.insert(id, Image::Encoded(data));
        self.image_origins.retain(|&(slot, _), _| slot != id);
        self.resident = resident;
        Ok(())
    }
    pub(crate) fn bind_image_memory(
        &mut self,
        id: u32,
        address: u32,
        memory: SharedMemory,
    ) -> Result<()> {
        ensure!(id < self.image_slot_limit.0, "image slot out of bounds");
        let resident = self.resident - self.images.get(&id).map_or(0, Image::size) + memory.len();
        ensure!(
            resident <= LIMIT,
            "drawing resources exceed {LIMIT_MIB} MiB"
        );
        let mut bytes = memory.read(0, memory.len())?;
        image::unpack_incremental(&mut bytes)?;
        image::relocate(&mut bytes, address, true)?;
        memory.write(0, &bytes)?;
        self.decoded_frames.get_mut().remove(id);
        self.images.insert(id, Image::Memory { memory, address });
        self.image_origins.retain(|&(slot, _), _| slot != id);
        self.resident = resident;
        Ok(())
    }
    pub(crate) fn load_sound(&mut self, id: u32, data: &[u8], flags: u32) -> Result<()> {
        ensure!(id < 256, "sound slot out of bounds");
        // Both foreground-only (Wana) and global-focus buffers use the same
        // decoded PCM. Background input/audio policy belongs to the host.
        ensure!(
            matches!(flags, 0 | 0x8000),
            "unresolved sound creation flags {flags:#x}"
        );
        let old = self
            .sounds
            .get(&id)
            .map_or(0, |sound| sound.samples.len() * 2);
        let retained = self.resident - old;
        let mut samples = Vec::new();
        let info = audio::decode(data, |packet| {
            let bytes = samples
                .len()
                .checked_add(packet.len())
                .and_then(|n| n.checked_mul(2))
                .context("audio buffer size overflow")?;
            ensure!(
                bytes <= LIMIT - retained,
                "drawing and audio resources exceed {LIMIT_MIB} MiB"
            );
            samples.extend_from_slice(packet);
            Ok(())
        })?;
        ensure!(
            matches!(info.channels, 1 | 2),
            "unsupported sound channel count"
        );
        self.resident = retained + samples.len() * 2;
        self.sounds.insert(
            id,
            Arc::new(Sound {
                sample_rate: info.sample_rate,
                channels: info.channels,
                samples,
            }),
        );
        Ok(())
    }
    pub(crate) fn release_sound(&mut self, id: u32) {
        if let Some(sound) = self.sounds.remove(&id) {
            self.resident -= sound.samples.len() * 2;
        }
    }
    /// Precondition: `resident` includes the PCM bytes in `sounds`.
    /// Postcondition: all static sounds are absent and their PCM budget is free.
    pub(crate) fn release_sounds(&mut self) {
        self.resident -= self
            .sounds
            .values()
            .map(|sound| sound.samples.len() * 2)
            .sum::<usize>();
        self.sounds.clear();
    }
    fn create_image(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
        count: u32,
    ) -> Result<()> {
        ensure!(
            id < self.image_slot_limit.0
                && width > 0
                && height > 0
                && width <= 16384
                && height <= 16384,
            "invalid image dimensions or slot"
        );
        ensure!(
            matches!(bytes_per_pixel, 3 | 4),
            "unsupported mutable image pixel size"
        );
        ensure!(
            count > 0 && count <= 65536,
            "invalid mutable image frame count"
        );
        let size = usize::try_from(u64::from(width) * u64::from(height) * 4 * u64::from(count))?;
        let resident = self
            .resident
            .checked_sub(self.images.get(&id).map_or(0, Image::size))
            .and_then(|value| value.checked_add(size))
            .context("image budget overflow")?;
        ensure!(
            resident <= LIMIT,
            "drawing resources exceed {LIMIT_MIB} MiB"
        );
        let mut frames = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut rgba = vec![0; size / count as usize];
            if bytes_per_pixel == 3 {
                for pixel in rgba.as_chunks_mut::<4>().0 {
                    pixel[3] = 255;
                }
            }
            frames.push(Surface {
                width,
                height,
                rgba,
            });
        }
        self.decoded_frames.get_mut().remove(id);
        self.images.insert(
            id,
            Image::Mutable {
                bytes_per_pixel,
                frames,
            },
        );
        self.image_origins.retain(|&(slot, _), _| slot != id);
        self.resident = resident;
        Ok(())
    }
    fn create_image_from_surface(&mut self, id: u32, surface: u32) -> Result<()> {
        let source = self
            .surfaces
            .get(&surface)
            .context("missing capture source")?;
        let [width, height] = [source.width, source.height];
        self.create_image(id, width, height, 3, 1)?;
        self.capture_surface(&SurfaceCapture {
            image: id,
            frame: 0,
            destination: [0, 0],
            size: [width as i32, height as i32],
            source: shiinario_scenario::SurfacePoint {
                id: surface,
                x: 0,
                y: 0,
            },
        })
    }
    fn fill_image(&mut self, id: u32, frame: u32, rect: [u32; 4], color: u32) -> Result<()> {
        let Image::Mutable {
            bytes_per_pixel,
            frames,
        } = self
            .images
            .get_mut(&id)
            .context("image slot is not loaded")?
        else {
            anyhow::bail!("rectangle fill requires a mutable image");
        };
        let frame = frames
            .get_mut(frame as usize)
            .context("image frame out of bounds")?;
        let [x, y, width, height] = rect;
        let right = x.checked_add(width).context("image rectangle overflow")?;
        let bottom = y.checked_add(height).context("image rectangle overflow")?;
        ensure!(
            right <= frame.width && bottom <= frame.height,
            "image rectangle out of bounds"
        );
        let [a, b, g, r] = color.to_le_bytes();
        // Preserve the original helper's unusual three-byte conversion.
        // See the original-code snapshots in docs/validation/image-probe.json.
        let pixel = if *bytes_per_pixel == 4 {
            [r, g, b, a]
        } else {
            [b, r, g, 255]
        };
        for row in y..bottom {
            let begin = (row as usize * frame.width as usize + x as usize) * 4;
            for dst in frame.rgba[begin..begin + width as usize * 4]
                .as_chunks_mut::<4>()
                .0
            {
                *dst = pixel;
            }
        }
        Ok(())
    }
    fn audio_stream_frequency(&self, handle: u32) -> Result<u32> {
        // Original 455fd0 calls IDirectSoundBuffer::GetFrequency (vtable +32).
        if handle == 0 {
            return Ok(0);
        }
        Ok(self
            .streams
            .get(&handle)
            .context("unknown audio stream in frequency query")?
            .sound
            .sample_rate)
    }

    fn audio_stream_duration(&self, handle: u32) -> Result<u32> {
        // Original 455850 truncates decoded PCM bytes * 1000 / bytes per second.
        let sound = &self
            .streams
            .get(&handle)
            .context("unknown audio stream in duration query")?
            .sound;
        let frames = sound.samples.len() / usize::from(sound.channels);
        Ok((frames as u64 * 1000 / u64::from(sound.sample_rate)) as u32)
    }

    fn set_audio_stream_loop(
        &mut self,
        handle: u32,
        start_ms: u32,
        end_ms: u32,
        repeats: u32,
    ) -> Result<()> {
        let stream = self
            .streams
            .get_mut(&handle)
            .context("unknown audio stream in loop setup")?;
        let stream =
            Arc::get_mut(stream).context("changing an active stream loop is unresolved")?;
        let count = stream.sound.samples.len() as u64 / u64::from(stream.sound.channels);
        let mut range = stream.loop_range.unwrap_or(AudioLoopRange {
            start: stream.loop_start_frame,
            end: count,
            repeats: 0,
        });
        if start_ms != u32::MAX {
            range.start = u64::from(start_ms) * u64::from(stream.sound.sample_rate) / 1000;
        }
        if end_ms != u32::MAX {
            let duration = count * 1000 / u64::from(stream.sound.sample_rate);
            range.end = if u64::from(end_ms) >= duration {
                count
            } else {
                u64::from(end_ms) * u64::from(stream.sound.sample_rate) / 1000
            };
        }
        if repeats != u32::MAX {
            range.repeats = repeats;
        }
        ensure!(
            range.start < range.end && range.end <= count,
            "invalid audio loop range"
        );
        stream.loop_range = Some(range);
        Ok(())
    }

    /// A reply here means actual asset I/O or buffer allocation completed.
    pub fn respond(&mut self, project: &Project, request: &PlatformRequest) -> Result<Option<u32>> {
        self.sync_raw_images()?;
        let reply = self.respond_inner(project, request)?;
        self.update_raw_images(request)?;
        Ok(reply)
    }
    fn respond_inner(
        &mut self,
        project: &Project,
        request: &PlatformRequest,
    ) -> Result<Option<u32>> {
        if let PlatformRequest::DrawingContext { surface } = request {
            let surface = if *surface == u32::MAX { 0 } else { *surface };
            ensure!(
                self.surfaces.contains_key(&surface),
                "drawing context surface is not allocated"
            );
            return Ok(Some(gdi::drawing_context(surface)?));
        }
        if let PlatformRequest::Gdi(command) = request {
            return self.gdi.respond(command, &self.surfaces).map(Some);
        }
        if let PlatformRequest::SetAudioStreamLoop {
            handle,
            start_ms,
            end_ms,
            repeats,
        } = request
        {
            self.set_audio_stream_loop(*handle, *start_ms, *end_ms, *repeats)?;
            return Ok(Some(1));
        }
        if let PlatformRequest::GetAudioStreamFrequency { handle } = request {
            return Ok(Some(self.audio_stream_frequency(*handle)?));
        }
        if let PlatformRequest::GetAudioStreamDuration { handle } = request {
            return Ok(Some(self.audio_stream_duration(*handle)?));
        }
        if let PlatformRequest::ImageFrameExists { id, frame } = request {
            return Ok(Some(u32::from(self.image_frame_exists(*id, *frame)?)));
        }
        if let PlatformRequest::GetAudioStreamVolume { handle } = request {
            return Ok(Some(if *handle == 0 {
                u32::MAX
            } else {
                self.streams
                    .get(handle)
                    .context("unknown audio stream in volume query")?
                    .volume
                    .percent()
            }));
        }
        match request {
            PlatformRequest::DrawImageGlyph {
                image,
                frame,
                position,
                character,
                style,
            } => {
                let Some(Image::Mutable { frames, .. }) = self.images.get_mut(image) else {
                    anyhow::bail!("image text target must be mutable");
                };
                let target = frames
                    .get_mut(*frame as usize)
                    .context("image text frame is missing")?;
                let size = [target.width, target.height];
                let stride = target.width as usize * 4;
                self.text_renderer.draw(
                    crate::text_render::Canvas {
                        pixels: &mut target.rgba,
                        size,
                        stride,
                        rgba: true,
                    },
                    *position,
                    *character,
                    style,
                )?;
            }
            PlatformRequest::DrawGlyph {
                surface,
                position,
                character,
                style,
            } => {
                let target = self
                    .surfaces
                    .get(surface)
                    .context("text surface is not allocated")?;
                let size = [target.width, target.height];
                let stride = target.stride;
                let damage = target.pixels.with_bytes_mut(|pixels| {
                    self.text_renderer.draw(
                        crate::text_render::Canvas {
                            rgba: false,
                            pixels,
                            size,
                            stride,
                        },
                        *position,
                        *character,
                        style,
                    )
                })?;
                if *surface == 0
                    && let Some(rect) = damage
                {
                    self.text_damage.push(rect);
                }
            }
            PlatformRequest::HitTestImages { x, y, items } => {
                return Ok(Some(self.hit_test_images(*x, *y, items)?));
            }
            PlatformRequest::DrawImages { id, items, clip } => {
                self.draw_images(*id, items, *clip)?
            }
            PlatformRequest::SetImageOrigin {
                id,
                frame,
                position,
            } => self.set_image_origin(*id, *frame, *position)?,
            PlatformRequest::BoxBlurImage(op) => self.box_blur_image(op)?,
            PlatformRequest::DrawBitmapGlyph {
                surface,
                position,
                width,
                height,
                color,
                pixels,
            } => {
                self.draw_bitmap_glyph(*surface, *position, *width, *height, *color, pixels)?;
            }
            PlatformRequest::ArchiveFileExists { archive, name } => {
                let found = match archive {
                    Some(arc) => project
                        .sizes_in_archives(name, std::slice::from_ref(arc))
                        .is_ok(),
                    None => {
                        project.loose_path_exists(name)?
                            || project.sizes_in_archives(name, &self.archives).is_ok()
                    }
                };
                return Ok(Some(u32::from(found)));
            }
            PlatformRequest::CopyArchiveFile { folder, name } => {
                if let Ok(bytes) = project
                    .read_with_archives(name, &self.archives)
                    .or_else(|_| project.read(name))
                {
                    let target = if folder.is_empty() {
                        name.clone()
                    } else if folder.ends_with('\\') || folder.ends_with('/') {
                        format!("{folder}{name}")
                    } else {
                        format!("{folder}\\{name}")
                    };
                    let _ = project.write_file(&target, &bytes);
                }
            }
            PlatformRequest::BlendSurfaces(blend) => self.blend_surfaces(blend)?,
            PlatformRequest::BlendImages(blend) => self.blend_images(blend)?,
            PlatformRequest::CopyImage(copy) => self.copy_image(copy)?,
            PlatformRequest::ArithmeticSurface(effect) => self.arithmetic_surface(effect)?,
            PlatformRequest::WaveSurface(effect) => self.wave_surface(effect)?,
            PlatformRequest::RippleSurface(effect) => self.ripple_surface(effect)?,
            PlatformRequest::PresentSurface {
                source,
                level,
                update,
            } => {
                self.present_surface(*source, *level)?;
                if *update {
                    self.invalidate_display(project.config.viewport.rect());
                }
            }
            PlatformRequest::CopySurface(copy)
            | PlatformRequest::CopySurfaceAndInvalidate(copy) => self.copy_surface(copy)?,
            PlatformRequest::BitBlt {
                copy,
                raster_operation,
            } => {
                ensure!(
                    *raster_operation == 0x00cc_0020,
                    "unsupported BitBlt raster operation {raster_operation:#x}"
                );
                self.copy_surface(copy)?;
            }
            PlatformRequest::PixelateSurface { copy, block_size } => {
                self.pixelate_surface(copy, *block_size)?
            }
            PlatformRequest::AffineImage(transform) => self.affine_image(transform)?,
            PlatformRequest::StretchSurface(stretch) => self.stretch_surface(stretch)?,
            PlatformRequest::DrawImageIntoImage {
                destination,
                position,
                source,
            } => self.draw_image_into_image(*destination, *position, *source)?,
            PlatformRequest::CaptureSurface(capture) => self.capture_surface(capture)?,
            PlatformRequest::MaskTransition(transition) => self.mask_transition(transition)?,
            PlatformRequest::FillSurface { id, rect, color } => {
                self.fill_surface(*id, *rect, *color)?
            }
            PlatformRequest::ClearSurface { id } => {
                self.clear_surface(*id)?;
            }
            PlatformRequest::LoadSound { id, name, flags } => {
                let bytes = project.read_with_archives(name, &self.archives)?;
                self.load_sound(*id, &bytes, *flags)?;
            }
            PlatformRequest::CreateImage {
                id,
                width,
                height,
                bytes_per_pixel,
                frames,
            } => self.create_image(*id, *width, *height, *bytes_per_pixel, *frames)?,
            PlatformRequest::CreateImageFromSurface { id, surface } => {
                self.create_image_from_surface(*id, *surface)?
            }
            PlatformRequest::FillImage {
                id,
                frame,
                x,
                y,
                width,
                height,
                color,
            } => self.fill_image(*id, *frame, [*x, *y, *width, *height], *color)?,
            PlatformRequest::CreateSurface {
                id,
                width,
                height,
                flags,
            } => self.create_surface(*id, *width, *height, *flags)?,
            PlatformRequest::ReleaseImage { id } => self.release_image(*id)?,
            PlatformRequest::ReleaseSurface { id } => self.release_surface(*id)?,
            PlatformRequest::LoadImage { id, name } => {
                let bytes = project.read_with_archives(name, &self.archives)?;
                self.load_image(*id, bytes)?;
            }
            _ => return Ok(None),
        }
        Ok(Some(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blend_surfaces_lut_matches_exact_division_across_aliasing_modes() {
        use shiinario_scenario::{SurfaceBlend, SurfacePoint};
        let mut resources = Resources::default();
        for id in 0..=2u32 {
            resources.create_surface(id, 4, 3, 0).unwrap();
        }
        let s0_init: Vec<u8> = (0..36u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(1))
            .collect();
        let s1_init: Vec<u8> = (0..36u8)
            .map(|i| i.wrapping_mul(19).wrapping_add(13))
            .collect();
        let expected_blend = |first: &[u8], second: &[u8], a: u32, b: u32| -> Vec<u8> {
            let total = a + b;
            let bias = (total - 1) / 2;
            first
                .iter()
                .zip(second)
                .map(|(&x, &y)| {
                    (((u32::from(x) * a + bias) / total) + ((u32::from(y) * b + bias) / total))
                        as u8
                })
                .collect()
        };
        for (dst, s0, s1) in [(0, 1, 2), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 0, 0)] {
            resources.surfaces[&0].pixels.write(0, &s0_init).unwrap();
            resources.surfaces[&1].pixels.write(0, &s1_init).unwrap();
            resources.surfaces[&2].pixels.write(0, &s0_init).unwrap();
            let first = resources.surfaces[&s0].pixels.read(0, 36).unwrap();
            let second = resources.surfaces[&s1].pixels.read(0, 36).unwrap();
            for [a, b] in [[35, 965], [1, 2], [128, 128], [65535, 1], [400, 0]] {
                resources.surfaces[&dst]
                    .pixels
                    .write(
                        0,
                        if dst == s0 {
                            &first
                        } else if dst == s1 {
                            &second
                        } else {
                            &[0xaa; 36]
                        },
                    )
                    .unwrap();
                resources
                    .blend_surfaces(&SurfaceBlend {
                        destination: SurfacePoint {
                            id: dst,
                            x: 0,
                            y: 0,
                        },
                        sources: [
                            SurfacePoint { id: s0, x: 0, y: 0 },
                            SurfacePoint { id: s1, x: 0, y: 0 },
                        ],
                        size: [4, 3],
                        weights: [a, b],
                    })
                    .unwrap();
                let got = resources.surfaces[&dst].pixels.read(0, 36).unwrap();
                assert_eq!(got, expected_blend(&first, &second, a, b));
            }
        }
    }

    #[test]
    fn validated_pixels_stay_unpainted_inside_a_damage_rectangle() {
        let mut resources = Resources::default();
        resources.create_surface(0, 4, 4, 0).unwrap();
        resources.commit_display([0, 0, 4, 4]);
        resources.fill_surface(0, [0, 0, 4, 4], [7, 8, 9]).unwrap();
        resources.invalidate_display([0, 0, 4, 4]);
        resources.validate_display([1, 1, 3, 3]);
        resources.paint_display().unwrap();
        let display = resources.display.as_ref().unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let inside = (1..3).contains(&x) && (1..3).contains(&y);
                let at = (y * 4 + x) * 4;
                assert_eq!(
                    &display.rgba[at..at + 3],
                    if inside { &[0, 0, 0] } else { &[7, 8, 9] }
                );
            }
        }
    }
    #[test]
    fn loop_setup_converts_time_preserves_sentinels_and_rejects_invalid_updates() {
        let mut resources = Resources::default();
        resources.streams.insert(
            1,
            Arc::new(AudioStream {
                sound: Sound {
                    sample_rate: 44100,
                    channels: 2,
                    samples: vec![0; 88246],
                },
                loop_start_frame: 0,
                first_block_frames: 1024,
                loop_range: None,
                volume: StreamVolume::default(),
            }),
        );
        resources
            .set_audio_stream_loop(1, 100, 1000, u32::MAX)
            .unwrap();
        let range = AudioLoopRange {
            start: 4410,
            end: 44123,
            repeats: 0,
        };
        assert_eq!(resources.streams[&1].loop_range, Some(range));
        resources
            .set_audio_stream_loop(1, u32::MAX, u32::MAX, 3)
            .unwrap();
        let range = AudioLoopRange {
            repeats: 3,
            ..range
        };
        assert_eq!(resources.streams[&1].loop_range, Some(range));
        assert!(
            resources
                .set_audio_stream_loop(1, 1001, u32::MAX, 0)
                .is_err()
        );
        assert_eq!(resources.streams[&1].loop_range, Some(range));
        let playing = resources.streams[&1].clone();
        assert!(
            resources
                .set_audio_stream_loop(1, 200, u32::MAX, 0)
                .is_err()
        );
        assert_eq!(playing.loop_range, Some(range));
        assert!(resources.set_audio_stream_loop(0, 0, 1, 0).is_err());
    }

    #[test]
    fn stream_frequency_uses_the_decoded_rate_and_handles_null() {
        let mut resources = Resources::default();
        assert_eq!(resources.audio_stream_frequency(0).unwrap(), 0);
        assert!(resources.audio_stream_frequency(1).is_err());
        for rate in [22050, 44100, 48000] {
            resources.streams.insert(
                1,
                Arc::new(AudioStream {
                    sound: Sound {
                        sample_rate: rate,
                        channels: 1,
                        samples: vec![0; 100],
                    },
                    loop_start_frame: 0,
                    first_block_frames: 100,
                    loop_range: None,
                    volume: StreamVolume::default(),
                }),
            );
            assert_eq!(resources.audio_stream_frequency(1).unwrap(), rate);
        }
    }

    #[test]
    fn stream_duration_uses_frames_and_truncates_partial_milliseconds() {
        let mut resources = Resources::default();
        assert!(resources.audio_stream_duration(0).is_err());
        for channels in [1, 2] {
            for (frames, expected) in [(0, 0), (44, 0), (45, 1), (44123, 1000), (88200, 2000)] {
                resources.streams.insert(
                    1,
                    Arc::new(AudioStream {
                        sound: Sound {
                            sample_rate: 44100,
                            channels,
                            samples: vec![0; frames * usize::from(channels)],
                        },
                        loop_start_frame: 0,
                        first_block_frames: frames,
                        loop_range: None,
                        volume: StreamVolume::default(),
                    }),
                );
                assert_eq!(resources.audio_stream_duration(1).unwrap(), expected);
            }
        }
    }

    #[test]
    fn draw_list_clip_uses_exclusive_right_bottom_and_preserves_other_pixels() {
        let mut resources = Resources::default();
        resources.create_surface(0, 4, 2, 0).unwrap();
        resources.create_image(1, 4, 2, 3, 1).unwrap();
        resources.fill_image(1, 0, [0, 0, 4, 2], 0x112233).unwrap();
        let items = [ImageDraw {
            image: 1,
            frame: 0,
            flags: 0x80000000,
            layer: 0,
            x: 0,
            y: 0,
            extra: [0; 2],
        }];
        resources
            .draw_images(0, &items, Some([1, 0, 3, 1]))
            .unwrap();
        let pixels = resources.surfaces[&0].pixels.read(0, 24).unwrap();
        assert_eq!(&pixels[..3], &[0; 3]);
        assert_ne!(&pixels[3..6], &[0; 3]);
        assert_eq!(&pixels[3..6], &pixels[6..9]);
        assert_eq!(&pixels[9..], &[0; 15]);
        resources
            .draw_images(0, &items, Some([3, 1, 1, 0]))
            .unwrap();
        assert_eq!(resources.surfaces[&0].pixels.read(0, 24).unwrap(), pixels);
        resources.draw_images(0, &items, None).unwrap();
        assert!(
            resources.surfaces[&0]
                .pixels
                .read(0, 24)
                .unwrap()
                .as_chunks::<3>()
                .0
                .iter()
                .all(|p| p == &pixels[3..6])
        );
    }
    #[test]
    fn image_composition_clips_and_combines_color_and_alpha() {
        let mut resources = Resources::default();
        resources.create_image(1, 3, 1, 4, 1).unwrap();
        resources.create_image(2, 2, 1, 4, 1).unwrap();
        resources
            .fill_image(1, 0, [0, 0, 3, 1], 0x20202040)
            .unwrap();
        resources
            .fill_image(2, 0, [0, 0, 2, 1], 0x80604080)
            .unwrap();
        resources
            .draw_image_into_image([1, 0], [-1, 0], [2, 0])
            .unwrap();
        assert_eq!(
            resources.frame(1, 0).unwrap().surface.rgba,
            [108, 82, 57, 160, 32, 32, 32, 64, 32, 32, 32, 64]
        );
        let before = resources.frame(1, 0).unwrap().surface;
        assert!(
            resources
                .draw_image_into_image([1, 0], [0, 0], [2, 1])
                .is_err()
        );
        assert_eq!(resources.frame(1, 0).unwrap().surface, before);
        resources
            .fill_image(1, 0, [0, 0, 1, 1], 0xaabbccff)
            .unwrap();
        resources
            .draw_image_into_image([1, 0], [1, 0], [1, 0])
            .unwrap();
        assert_eq!(
            &resources.frame(1, 0).unwrap().surface.rgba[4..8],
            &[0xaa, 0xbb, 0xcc, 255]
        );
    }
    #[test]
    fn capture_clips_both_rectangles_and_converts_padded_bgr_to_rgba() {
        use shiinario_scenario::SurfacePoint;
        let mut resources = Resources::default();
        resources.create_surface(2, 2, 2, 0).unwrap();
        resources.surfaces[&2]
            .pixels
            .write(0, &[1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 99, 99])
            .unwrap();
        resources.create_image(30, 2, 2, 4, 1).unwrap();
        let operation = SurfaceCapture {
            image: 30,
            frame: 0,
            destination: [-1, 0],
            size: [3, 3],
            source: SurfacePoint { id: 2, x: 0, y: -1 },
        };
        resources.capture_surface(&operation).unwrap();
        let Image::Mutable { frames, .. } = &resources.images[&30] else {
            panic!()
        };
        assert_eq!(&frames[0].rgba[8..12], &[6, 5, 4, 255]);
        assert_eq!(&frames[0].rgba[..8], &[0; 8]);
        assert_eq!(&frames[0].rgba[12..], &[0; 4]);
    }
    #[test]
    fn stretch_clips_destination_and_preserves_padding_and_failed_draws() {
        use shiinario_scenario::SurfacePoint;
        let mut resources = Resources::default();
        resources.create_surface(1, 2, 1, 0).unwrap();
        resources.create_surface(0, 3, 2, 0).unwrap();
        resources.surfaces[&1]
            .pixels
            .write(0, &[1, 2, 3, 4, 5, 6, 99, 99])
            .unwrap();
        let mut operation = SurfaceStretch {
            destination: SurfacePoint { id: 0, x: -1, y: 0 },
            destination_size: [4, 2],
            source: SurfacePoint { id: 1, x: 0, y: 0 },
            source_size: [2, 1],
            mode: 0xcc0020,
        };
        resources.stretch_surface(&operation).unwrap();
        let expected = [1, 2, 3, 4, 5, 6, 4, 5, 6, 0, 0, 0].repeat(2);
        assert_eq!(resources.surfaces[&0].pixels.read(0, 24).unwrap(), expected);
        operation.mode = 0;
        assert!(resources.stretch_surface(&operation).is_err());
        assert_eq!(resources.surfaces[&0].pixels.read(0, 24).unwrap(), expected);
    }
    #[test]
    fn image_from_surface_copies_padded_rows_and_replaces_only_the_image() {
        let mut resources = Resources::default();
        resources.create_surface(3, 3, 2, 0).unwrap();
        let pixels = resources.surface_memory(3).unwrap();
        pixels
            .write(
                0,
                &[
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 0xde, 0xad, 0xbe, 10, 11, 12, 13, 14, 15, 16, 17,
                    18, 0xef, 0xca, 0xfe,
                ],
            )
            .unwrap();
        resources.create_image(31, 1, 1, 4, 2).unwrap();
        resources.set_image_origin(31, 0, [17, -9]).unwrap();
        let previous = resources.frame(31, 0).unwrap().surface;
        let resident = resources.resident_bytes();
        assert!(resources.create_image_from_surface(31, 4).is_err());
        assert!(resources.create_image_from_surface(256, 3).is_err());
        assert_eq!(resources.frame(31, 0).unwrap().surface, previous);
        assert_eq!(resources.image_bounds(31, 0).unwrap(), [17, -9, 18, -8]);
        assert_eq!(resources.resident_bytes(), resident);

        resources.create_image_from_surface(31, 3).unwrap();
        let frame = resources.frame(31, 0).unwrap();
        assert_eq!(resources.image_bounds(31, 0).unwrap(), [0, 0, 3, 2]);
        assert_eq!(frame.methods, [2; 6]);
        assert_eq!(
            frame.surface.rgba,
            [
                3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255, 15, 14, 13, 255, 18, 17,
                16, 255,
            ]
        );
        assert!(resources.frame(31, 1).is_err());
        assert_eq!(resources.resident_bytes(), 48);
        pixels.write(0, &[99; 24]).unwrap();
        assert_eq!(resources.frame(31, 0).unwrap().surface, frame.surface);
        resources.fill_image(31, 0, [0, 0, 1, 1], 0x112233).unwrap();
        assert_eq!(
            &resources.frame(31, 0).unwrap().surface.rgba[..4],
            &[34, 0, 17, 255]
        );
        assert_eq!(pixels.read(0, 24).unwrap(), [99; 24]);
    }
    #[test]
    fn malformed_mutable_image_operations_preserve_existing_pixels_and_budget() {
        let mut resources = Resources::default();
        resources.create_image(1, 3, 2, 4, 2).unwrap();
        resources
            .fill_image(1, 1, [0, 0, 3, 2], 0x80112233)
            .unwrap();
        let previous = resources.frame(1, 1).unwrap().surface;
        for rect in [[0, 0, 4, 2], [0, 1, 3, 2], [u32::MAX, 0, 2, 2]] {
            assert!(resources.fill_image(1, 1, rect, 0).is_err());
            assert_eq!(resources.frame(1, 1).unwrap().surface, previous);
        }
        assert!(resources.fill_image(1, 2, [0, 0, 1, 1], 0).is_err());
        assert!(resources.create_image(1, 16384, 16384, 4, 65536).is_err());
        assert!(resources.create_image(1, 2, 2, 2, 1).is_err());
        assert_eq!(resources.resident_bytes(), 48);
        assert_eq!(resources.frame(1, 1).unwrap().surface, previous);
        resources.create_image(1, 1, 1, 3, 1).unwrap();
        assert_eq!(resources.resident_bytes(), 4);
        assert_eq!(resources.frame(1, 0).unwrap().surface.rgba, [0, 0, 0, 255]);
        assert!(resources.frame(1, 1).is_err());
    }
    #[test]
    fn queued_display_damage_reads_current_pixels_and_preserves_holes() {
        let mut resources = Resources::default();
        resources.create_surface(0, 3, 1, 0).unwrap();
        resources.fill_surface(0, [0, 0, 3, 1], [255; 3]).unwrap();
        resources.commit_display([0, 0, 3, 1]);
        let previous = resources.display().unwrap().clone();
        resources.fill_surface(0, [0, 0, 3, 1], [0; 3]).unwrap();
        for rect in [[-10, -10, 1, 1], [0, 0, 1, 1], [2, 0, 9, 9], [1, 0, 1, 1]] {
            resources.invalidate_display(rect);
        }
        assert_eq!(resources.display(), Some(&previous));
        assert_eq!(resources.display_damage.0.len(), 2);
        resources
            .fill_surface(0, [0, 0, 1, 1], [12, 34, 56])
            .unwrap();
        assert_eq!(resources.paint_display(), Some([0, 0, 3, 1]));
        assert_eq!(
            resources.display().unwrap().rgba,
            [12, 34, 56, 255, 255, 255, 255, 255, 0, 0, 0, 255]
        );
        resources.fill_surface(0, [0, 0, 3, 1], [99; 3]).unwrap();
        assert_eq!(resources.paint_display(), None);
        assert_eq!(&resources.display().unwrap().rgba[..4], &[12, 34, 56, 255]);
    }
    #[test]
    fn display_retains_text_outside_invalidated_rect_and_unfinished_drawing() {
        let mut resources = Resources::default();
        resources.create_surface(0, 3, 2, 0).unwrap();
        resources.fill_surface(0, [0, 0, 3, 2], [255; 3]).unwrap();
        resources.commit_display([0, 0, 3, 2]);
        let completed = resources.display().unwrap().clone();

        // A new composition clears the working DIB before redrawing text.
        // Window expose/resize must keep the previously submitted pixels.
        resources.fill_surface(0, [0, 0, 3, 2], [0; 3]).unwrap();
        assert_eq!(resources.display(), Some(&completed));
        // Updating an animated cursor must not erase text outside its RECT.
        resources
            .fill_surface(0, [1, 1, 1, 1], [12, 34, 56])
            .unwrap();
        resources.commit_display([1, 1, 2, 2]);
        let mut expected = completed;
        expected.rgba[16..20].copy_from_slice(&[12, 34, 56, 255]);
        assert_eq!(resources.display(), Some(&expected));
        for rect in [[2, 1, 1, 2], [0, 0, 0, 2], [-3, -2, -1, -1]] {
            resources.commit_display(rect);
            assert_eq!(resources.display(), Some(&expected));
        }
        resources.commit_display([-10, -10, i32::MAX, i32::MAX]);
        assert_eq!(resources.display(), resources.surface(0).as_ref());
    }
    #[test]
    fn surface_replacement_preserves_budget_and_failed_replacement_keeps_pixels() {
        let mut resources = Resources::default();
        resources.create_surface(2, 800, 600, 0).unwrap();
        assert_eq!(resources.resident_bytes(), 800 * 600 * 3);
        assert_eq!(&resources.surface(2).unwrap().rgba[..4], &[0, 0, 0, 255]);
        assert!(resources.create_surface(2, 16384, 16384, 0).is_err());
        assert_eq!(resources.surface(2).unwrap().width, 800);
        resources.create_surface(2, 2, 3, 0).unwrap();
        assert_eq!(resources.resident_bytes(), 24);
        assert!(resources.create_surface(256, 2, 3, 0).is_err());
    }
    #[test]
    fn shared_bgr_surface_observes_script_writes_and_preserves_row_padding() {
        let mut resources = Resources::default();
        resources.create_surface(2, 1, 2, 0).unwrap();
        let pixels = resources.surface_memory(2).unwrap();
        assert_eq!(pixels.len(), 8);
        pixels.write(0, &[3, 2, 1, 99, 6, 5, 4, 88]).unwrap();
        assert_eq!(
            resources.surface(2).unwrap().rgba,
            [1, 2, 3, 255, 4, 5, 6, 255]
        );
        resources
            .fill_surface(2, [0, 1, 1, 1], [10, 20, 30])
            .unwrap();
        assert_eq!(pixels.read(0, 8).unwrap(), [3, 2, 1, 99, 30, 20, 10, 88]);
        assert!(resources.create_surface(2, 1, 2, 1).is_err());
        assert!(pixels.same_region(&resources.surface_memory(2).unwrap()));
        resources.create_surface(2, 1, 2, 0).unwrap();
        assert!(!pixels.same_region(&resources.surface_memory(2).unwrap()));
        assert_eq!(
            resources.surface(2).unwrap().rgba,
            [0, 0, 0, 255, 0, 0, 0, 255]
        );
    }
    #[test]
    fn invalid_image_does_not_replace_an_existing_slot() {
        let mut data = b"S25\0".to_vec();
        data.extend(0u32.to_le_bytes());
        let mut resources = Resources::default();
        resources.load_image(10, data.clone()).unwrap();
        assert!(resources.load_image(10, vec![1, 2, 3]).is_err());
        assert!(matches!(&resources.images[&10], Image::Encoded(bytes) if bytes == &data));
        assert_eq!(resources.resident_bytes(), 8);
        assert!(resources.frame(10, 0).is_err());
    }
    #[test]
    fn loaded_sound_owns_pcm_after_the_input_buffer_changes() {
        let mut data =
            include_bytes!("../../shiinario_assets/tests/fixtures/garbro/pad-1.pad").to_vec();
        let mut resources = Resources::default();
        resources.load_sound(1, &data, 0x8000).unwrap();
        let sound = resources.sound_buffer(1).unwrap().clone();
        let samples = sound.samples.clone();
        data.fill(0);
        assert!(resources.load_sound(1, &data, 0).is_err());
        assert_eq!(resources.sound_buffer(1).unwrap().samples, samples);
        assert_eq!(sound.samples, samples);
        assert!(!samples.is_empty());
        resources.release_sound(1);
        assert!(resources.sound_buffer(1).is_none());
        assert_eq!(resources.resident_bytes(), 0);
        resources.release_sound(1);
    }
    #[test]
    fn releasing_all_sounds_returns_only_the_static_sound_budget() {
        let data = include_bytes!("../../shiinario_assets/tests/fixtures/garbro/pad-1.pad");
        let mut resources = Resources::default();
        resources.create_surface(0, 2, 2, 0).unwrap();
        let retained = resources.resident_bytes();
        for id in [0, 127, 255] {
            resources.load_sound(id, data, 0).unwrap();
        }
        let sound = resources.sound_buffer(255).unwrap();
        assert_eq!(Arc::strong_count(&sound), 2);
        assert!(resources.resident_bytes() > retained);
        resources.release_sounds();
        resources.release_sounds();
        assert_eq!(resources.resident_bytes(), retained);
        assert_eq!(Arc::strong_count(&sound), 1);
        for id in [0, 127, 255] {
            assert!(resources.sound_buffer(id).is_none());
        }
        assert_eq!(resources.surface(0).unwrap().rgba.len(), 16);
        resources.load_sound(255, data, 0).unwrap();
        assert!(resources.sound_buffer(255).is_some());
    }
    #[test]
    fn image_origins_affect_bounds_rendering_and_reset_on_replacement() {
        let mut resources = Resources::default();
        resources.create_image(3, 1, 1, 4, 2).unwrap();
        resources
            .fill_image(3, 1, [0, 0, 1, 1], 0xff00_00ff)
            .unwrap();
        resources.set_image_origin(3, 1, [1, 1]).unwrap();
        assert_eq!(resources.image_bounds(3, 1).unwrap(), [1, 1, 2, 2]);
        assert_eq!(
            (
                resources.frame(3, 1).unwrap().x,
                resources.frame(3, 1).unwrap().y
            ),
            (1, 1)
        );
        resources.create_surface(0, 2, 2, 0).unwrap();
        let item = ImageDraw {
            image: 3,
            frame: 1,
            flags: 0x8000_0000,
            layer: 0,
            x: 0,
            y: 0,
            extra: [77, 0],
        };
        resources
            .draw_images(0, std::slice::from_ref(&item), None)
            .unwrap();
        assert_eq!(
            &resources.surface(0).unwrap().rgba[12..16],
            &[255, 0, 0, 255]
        );
        assert_eq!(
            resources
                .hit_test_images(1, 1, std::slice::from_ref(&item))
                .unwrap(),
            77
        );
        assert_eq!(resources.hit_test_images(0, 0, &[item]).unwrap(), u32::MAX);
        resources.create_image(3, 1, 1, 4, 2).unwrap();
        assert_eq!(resources.image_bounds(3, 1).unwrap(), [0, 0, 1, 1]);
        assert!(resources.set_image_origin(3, 2, [0, 0]).is_err());
    }
    #[test]
    fn frame_existence_distinguishes_empty_frames_and_missing_table_entries() {
        let mut data = b"S25\0".to_vec();
        for word in [3u32, 20, 0, 20, 0, 0, 0, 0, 0] {
            data.extend(word.to_le_bytes());
        }
        let mut resources = Resources::default();
        resources.load_image(1, data).unwrap();
        for (frame, exists) in [
            (0, true),
            (1, false),
            (2, true),
            (3, false),
            (u32::MAX, false),
        ] {
            assert_eq!(resources.image_frame_exists(1, frame).unwrap(), exists);
        }
        resources.create_image(2, 1, 1, 4, 2).unwrap();
        assert!(resources.image_frame_exists(2, 1).unwrap());
        assert!(!resources.image_frame_exists(2, 2).unwrap());
        assert!(resources.image_frame_exists(3, 0).is_err());
    }
    #[test]
    fn decoded_images_are_reused_until_a_slot_is_replaced() {
        let mut data = b"S25\0".to_vec();
        for word in [1u32, 12, 1, 1, 0, 0, 0, 36] {
            data.extend(word.to_le_bytes());
        }
        data.extend([5, 0, 1, 0x60, 3, 2, 1]);
        let mut resources = Resources::default();
        resources.load_image(2, data.clone()).unwrap();
        let first = resources.decoded_frame(2, 0).unwrap();
        assert!(Arc::ptr_eq(&first, &resources.decoded_frame(2, 0).unwrap()));
        resources.set_image_origin(2, 0, [4, 5]).unwrap();
        assert_eq!(
            (
                resources.frame(2, 0).unwrap().x,
                resources.frame(2, 0).unwrap().y
            ),
            (4, 5)
        );
        data[40] = 9;
        resources.load_image(2, data).unwrap();
        let replaced = resources.decoded_frame(2, 0).unwrap();
        assert!(!Arc::ptr_eq(&first, &replaced));
        assert_eq!(replaced.surface.rgba, [1, 2, 9, 255]);
        resources.release_image(2).unwrap();
        assert!(resources.frame(2, 0).is_err());
    }

    #[test]
    fn memory_image_reads_changes_through_relocated_pointers() {
        let mut data = b"S25\0".to_vec();
        for word in [1u32, 12, 1, 1, 0, 0, 0, 36] {
            data.extend(word.to_le_bytes());
        }
        data.extend([5, 0, 1, 0x60, 3, 2, 1]);
        let memory = SharedMemory::from_bytes(data).unwrap();
        let mut resources = Resources::default();
        resources
            .bind_image_memory(2, 0x2000_0000, memory.clone())
            .unwrap();
        assert_eq!(memory.read(8, 4).unwrap(), 0x2000_000cu32.to_le_bytes());
        assert_eq!(memory.read(32, 4).unwrap(), 0x2000_0024u32.to_le_bytes());
        assert_eq!(resources.frame(2, 0).unwrap().surface.rgba, [1, 2, 3, 255]);
        let previous = resources.decoded_frame(2, 0).unwrap();
        assert!(Arc::ptr_eq(
            &previous,
            &resources.decoded_frame(2, 0).unwrap()
        ));
        memory.write(40, &[9]).unwrap();
        memory.write(20, &5u32.to_le_bytes()).unwrap();
        assert_eq!(resources.frame(2, 0).unwrap().surface.rgba, [1, 2, 9, 255]);
        assert!(!Arc::ptr_eq(
            &previous,
            &resources.decoded_frame(2, 0).unwrap()
        ));
        assert_eq!(resources.image_bounds(2, 0).unwrap(), [5, 0, 6, 1]);
        resources.set_image_origin(2, 0, [-7, 11]).unwrap();
        assert_eq!(resources.image_bounds(2, 0).unwrap(), [-7, 11, -6, 12]);
        assert_eq!(
            memory.read(20, 8).unwrap(),
            [(-7i32).to_le_bytes(), 11i32.to_le_bytes()].concat()
        );
        memory.write(8, &u32::MAX.to_le_bytes()).unwrap();
        assert!(resources.frame(2, 0).is_err());
    }
    #[test]
    fn bind_image_memory_unpacks_incremental_template_before_raw_pixel_writes() {
        let mut data = b"S25\0".to_vec();
        // 1 frame (2x1), flags = 0x8000_0000 (incremental), row @ 36.
        for word in [1u32, 12, 2, 1, 0, 0, 0x8000_0000, 36] {
            data.extend(word.to_le_bytes());
        }
        // row @ 36: len=8, control=0x4002 (method 2 literal BGR24, count=2), zeroed template.
        data.extend([8, 0, 2, 0x40, 0, 0, 0, 0, 0, 0]);
        let memory = SharedMemory::from_bytes(data).unwrap();
        let mut resources = Resources::default();
        resources
            .bind_image_memory(0x1b, 0x2000_0000, memory.clone())
            .unwrap();
        assert_eq!(memory.read(12 + 16, 4).unwrap(), 0u32.to_le_bytes());
        // Overwrite raw BGR24 pixels directly (like a screen-capture x86 helper).
        memory.write(40, &[10, 20, 30, 40, 50, 60]).unwrap();
        assert_eq!(
            resources.frame(0x1b, 0).unwrap().surface.rgba,
            [30, 20, 10, 255, 60, 50, 40, 255]
        );
    }
    #[test]
    fn raw_image_memory_includes_zeroed_trailing_guard_row_for_bilinear_taps() {
        let mut resources = Resources::default();
        resources.create_image(10, 4, 3, 4, 1).unwrap();
        let stride = resources.image_stride(10, 0).unwrap() as usize;
        let (memory, last_pixel_offset) = resources.image_pixels(10, 0, [3, 2]).unwrap();
        // Bilinear 2x2 taps at the bottom-right pixel read +4, +stride, and +stride+4.
        assert_eq!(memory.read(last_pixel_offset + 4, 4).unwrap(), [0; 4]);
        assert_eq!(memory.read(last_pixel_offset + stride, 4).unwrap(), [0; 4]);
        assert_eq!(
            memory.read(last_pixel_offset + stride + 4, 4).unwrap(),
            [0; 4]
        );
        // Writing pixel (0, 0) round-trips through `sync_raw_images` with exact dimensions.
        let (_, first_offset) = resources.image_pixels(10, 0, [0, 0]).unwrap();
        memory.write(first_offset, &[255, 10, 20, 30]).unwrap();
        resources.sync_raw_images().unwrap();
        let surface = resources.frame(10, 0).unwrap().surface;
        assert_eq!((surface.width, surface.height), (4, 3));
        assert_eq!(&surface.rgba[..4], &[30, 20, 10, 255]);
    }
    #[test]
    fn clearing_surface_zeros_pixels_and_row_padding_in_shared_memory() {
        let mut resources = Resources::default();
        resources.create_surface(1, 1, 2, 0).unwrap();
        let memory = resources.surface_memory(1).unwrap();
        memory.write(0, &[255; 8]).unwrap();
        resources.clear_surface(1).unwrap();
        assert_eq!(memory.read(0, 8).unwrap(), [0; 8]);
        assert_eq!(
            resources.surface(1).unwrap().rgba,
            [0, 0, 0, 255, 0, 0, 0, 255]
        );
        assert!(resources.clear_surface(2).is_err());
    }
    #[test]
    fn draw_images_supports_tint_silhouette_and_additive_modes() {
        let mut resources = Resources::default();
        resources.create_surface(0, 1, 1, 0).unwrap();
        resources.create_image(1, 1, 1, 4, 1).unwrap();
        let (img_mem, offset) = resources.image_pixels(1, 0, [0, 0]).unwrap();
        // Raw S25/RGBA pixel stored as [A, B, G, R] = [255, 100, 160, 200].
        img_mem.write(offset, &[255, 100, 160, 200]).unwrap();
        resources.sync_raw_images().unwrap();

        // 0xA000_0080: 50% color tint toward black (extra[1] = 0), matching MAHOST menu dim.
        resources
            .draw_images(
                0,
                &[ImageDraw {
                    image: 1,
                    frame: 0,
                    flags: 0xa000_0080,
                    layer: 0,
                    x: 0,
                    y: 0,
                    extra: [0, 0],
                }],
                None,
            )
            .unwrap();
        assert_eq!(resources.surface(0).unwrap().rgba, [100, 80, 50, 255]);

        // 0xE000_0080: 50% silhouette blend toward BGR (20, 40, 60) over existing [100, 80, 50].
        resources
            .draw_images(
                0,
                &[ImageDraw {
                    image: 1,
                    frame: 0,
                    flags: 0xe000_0080,
                    layer: 0,
                    x: 0,
                    y: 0,
                    extra: [0, 20 | (40 << 8) | (60 << 16)],
                }],
                None,
            )
            .unwrap();
        assert_eq!(resources.surface(0).unwrap().rgba, [80, 60, 35, 255]);

        // 0x9000_0100: 100% additive blend (method 5 scales by alpha 255 >> 8) with R saturation.
        resources
            .draw_images(
                0,
                &[ImageDraw {
                    image: 1,
                    frame: 0,
                    flags: 0x9000_0100,
                    layer: 0,
                    x: 0,
                    y: 0,
                    extra: [0, 0],
                }],
                None,
            )
            .unwrap();
        assert_eq!(resources.surface(0).unwrap().rgba, [255, 219, 134, 255]);
    }
}
