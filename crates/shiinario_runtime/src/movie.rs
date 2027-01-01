//! Legacy movie slots. MPEG video is decoded incrementally; only compressed
//! input, PCM audio and a small look-ahead of video frames remain resident.
use crate::{
    resources::{AudioStream, Resources, Sound, StreamVolume, Surface},
    session::Host,
};
use anyhow::{Context, Result, ensure};
use na_mpeg2_decoder::{Frame, MpegAudioPipeline, MpegVideoPipeline, frame_to_rgba_bt601_limited};
use shiinario_scenario::{
    MovieCommand, PlatformRequest, SharedMemory, SurfacePoint, SurfaceStretch,
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
};

const MEMORY_LIMIT: usize = 256 * 1024 * 1024;
const CHUNK: usize = 2048;
const FRAMES_PER_UPDATE: usize = 4;
// Resource audio handles live in the VM heap address range, below this range.
const AUDIO_HANDLE: u32 = 0xf000_0000;
const STOPPED: u32 = 0x20d;
const PLAYING: u32 = 0x20e;
const PAUSED: u32 = 0x211;

struct Video {
    bytes: Arc<[u8]>,
    decoder: MpegVideoPipeline,
    offset: usize,
    frames: VecDeque<Arc<Frame>>,
    eof: bool,
    interval_us: u64,
    origin_us: i64,
    last_us: Option<u64>,
    next: Option<(u64, Arc<Frame>)>,
    end_us: u64,
}
impl Video {
    fn new(bytes: Arc<[u8]>, interval_us: u64, origin_us: i64) -> Self {
        Self {
            bytes,
            decoder: MpegVideoPipeline::new(),
            offset: 0,
            frames: VecDeque::new(),
            eof: false,
            interval_us,
            origin_us,
            last_us: None,
            next: None,
            end_us: 0,
        }
    }
    fn next_frame(&mut self) -> Result<Option<(u64, Arc<Frame>)>> {
        while self.frames.is_empty() && !self.eof {
            if self.offset == self.bytes.len() {
                self.decoder.flush_with(|f| self.frames.push_back(f))?;
                self.eof = true;
            } else {
                let end = (self.offset + CHUNK).min(self.bytes.len());
                self.decoder
                    .push_with(&self.bytes[self.offset..end], None, |f| {
                        self.frames.push_back(f)
                    })?;
                self.offset = end;
            }
            let buffered: usize = self.frames.iter().map(|f| f.width * f.height * 4).sum();
            ensure!(
                buffered <= 64 * 1024 * 1024,
                "movie frame look-ahead exceeds 64 MiB"
            );
        }
        let Some(frame) = self.frames.pop_front() else {
            return Ok(None);
        };
        let pts = frame
            .pts_90k
            .map(|pts| (pts * 100 / 9 - self.origin_us).max(0) as u64);
        // PES packets need not timestamp every picture. Repeated timestamps
        // use the sequence frame rate, as in the Siglus streaming player.
        let time = match self.last_us {
            None => pts.unwrap_or(0),
            Some(last) => pts
                .filter(|pts| *pts > last)
                .unwrap_or(last + self.interval_us),
        };
        self.last_us = Some(time);
        self.end_us = time + self.interval_us;
        Ok(Some((time, frame)))
    }
    fn frame_at(&mut self, time_us: u64) -> Result<Option<Arc<Frame>>> {
        let mut latest = None;
        let mut remaining = FRAMES_PER_UPDATE;
        while remaining > 0 {
            if self.next.is_none() {
                self.next = self.next_frame()?;
            }
            match &self.next {
                Some((time, _)) if *time <= time_us => {
                    latest = self.next.take().map(|(_, frame)| frame);
                    remaining -= 1;
                }
                _ => remaining = 0,
            }
        }
        Ok(latest)
    }
    fn finished(&self, time_us: u64) -> bool {
        self.eof && self.next.is_none() && self.frames.is_empty() && time_us >= self.end_us
    }
}

struct PresentationStamp {
    rect: [i32; 4],
    source: SharedMemory,
    destination: SharedMemory,
    source_revision: u64,
    destination_revision: u64,
}
impl PresentationStamp {
    fn matches(&self, rect: [i32; 4], source: &SharedMemory, destination: &SharedMemory) -> bool {
        self.rect == rect
            && self.source.same_region(source)
            && self.destination.same_region(destination)
            && self.source_revision == source.revision()
            && self.destination_revision == destination.revision()
    }
}

#[derive(Clone, Copy)]
enum MovieOutput {
    /// Legacy 05B5 path: writes every decoded frame into `surface` scaled to `rect`.
    Legacy,
    /// DirectShow 05C9 path: decodes frames until drawn explicitly, unless attached to a target.
    DirectShow {
        direct_surface: Option<u32>,
        target: Option<(u32, [i32; 2])>,
    },
}

struct Movie {
    last_presentation: Option<PresentationStamp>,
    output: MovieOutput,
    last_frame: Option<Surface>,
    video: Video,
    audio: Option<Sound>,
    audio_delay_ms: u64,
    active_audio: Option<Arc<AudioStream>>,
    dimensions: [u32; 2],
    surface: u32,
    rect: [i32; 4],
    state: u32,
    looping: bool,
    loops: u32,
    volume: u32,
    position_ms: u64,
    clock_ms: u32,
}
impl Movie {
    fn open(bytes: Vec<u8>, surface: u32, flags: u32) -> Result<Self> {
        ensure!(
            bytes.len() <= MEMORY_LIMIT,
            "compressed movie exceeds 256 MiB"
        );
        let header = bytes
            .windows(8)
            .find(|b| b[..4] == [0, 0, 1, 0xb3])
            .context("unsupported movie format: expected MPEG-1/2 video")?;
        let dimensions = [
            u32::from(header[4]) * 16 + u32::from(header[5] >> 4),
            u32::from(header[5] & 15) * 256 + u32::from(header[6]),
        ];
        ensure!(
            dimensions.iter().all(|v| *v > 0 && *v <= 4096),
            "invalid movie dimensions"
        );
        let (numerator, denominator) = match header[7] & 15 {
            1 => (24000, 1001),
            2 => (24, 1),
            3 => (25, 1),
            4 => (30000, 1001),
            5 => (30, 1),
            6 => (50, 1),
            7 => (60000, 1001),
            8 => (60, 1),
            _ => anyhow::bail!("invalid MPEG frame rate"),
        };
        let interval_us = 1_000_000 * denominator / numerator;
        let mut pipeline = MpegAudioPipeline::new();
        let mut audio = None::<Sound>;
        let mut audio_pts = None;
        let mut audio_error = None;
        for chunk in bytes.chunks(64 * 1024) {
            pipeline.push_with(chunk, None, |a| {
                if audio_error.is_some() {
                    return;
                }
                if !matches!(a.channels, 1 | 2) || a.sample_rate == 0 {
                    audio_error = Some("unsupported movie audio format");
                    return;
                }
                let sound = audio.get_or_insert_with(|| {
                    audio_pts = Some(a.pts_ms);
                    Sound {
                        channels: a.channels as u8,
                        sample_rate: a.sample_rate,
                        samples: Vec::new(),
                    }
                });
                if sound.channels != a.channels as u8 || sound.sample_rate != a.sample_rate {
                    audio_error = Some("movie audio format changes during playback");
                    return;
                }
                if (sound.samples.len() + a.samples.len()) * 2 + bytes.len() > MEMORY_LIMIT {
                    audio_error = Some("movie input and PCM exceed 256 MiB");
                    return;
                }
                sound.samples.extend(
                    a.samples
                        .iter()
                        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16),
                );
            })?;
            if let Some(error) = audio_error {
                anyhow::bail!("{error}");
            }
        }
        let mut video = Video::new(bytes.into(), interval_us, 0);
        let (_, first) = video
            .next_frame()?
            .context("movie contains no decoded video frames")?;
        let video_origin = first.pts_90k.map_or(0, |pts| pts * 100 / 9);
        let origin = audio_pts.map_or(video_origin, |pts| (pts * 1000).min(video_origin));
        let first_time = (video_origin - origin).max(0) as u64;
        video.origin_us = origin;
        video.last_us = Some(first_time);
        video.end_us = first_time + interval_us;
        video.next = Some((first_time, first));
        Ok(Self {
            last_presentation: None,
            output: MovieOutput::Legacy,
            last_frame: None,
            video,
            audio,
            audio_delay_ms: audio_pts.map_or(0, |pts| (pts - origin / 1000).max(0) as u64),
            active_audio: None,
            dimensions,
            surface,
            rect: [0, 0, dimensions[0] as i32, dimensions[1] as i32],
            state: STOPPED,
            looping: flags != 0,
            loops: 0,
            volume: 100,
            position_ms: 0,
            clock_ms: 0,
        })
    }
    fn resident(&self) -> usize {
        // Reserve both the decoded track and the mixer-owned playback copy,
        // including any leading silence used to align audio and video PTS.
        self.video.bytes.len()
            + self.audio.as_ref().map_or(0, |a| {
                let silence =
                    self.audio_delay_ms * u64::from(a.sample_rate) / 1000 * u64::from(a.channels);
                a.samples.len() * 4 + silence as usize * 2
            })
    }
    fn rewind_video(&mut self) {
        self.video = Video::new(
            self.video.bytes.clone(),
            self.video.interval_us,
            self.video.origin_us,
        );
    }
    fn audio_end_ms(&self) -> u64 {
        self.audio.as_ref().map_or(0, |a| {
            self.audio_delay_ms
                + (a.samples.len() as u64 * 1000)
                    .div_ceil(u64::from(a.sample_rate) * u64::from(a.channels))
        })
    }
    fn stop_audio(&mut self, id: u32, host: &mut impl Host) -> Result<()> {
        if self.active_audio.take().is_some() {
            host.stop_stream(AUDIO_HANDLE + id)?;
        }
        Ok(())
    }
    fn start_audio(&mut self, id: u32, host: &mut impl Host) -> Result<()> {
        self.stop_audio(id, host)?;
        let Some(audio) = &self.audio else {
            return Ok(());
        };
        let channels = usize::from(audio.channels);
        let start = (self.position_ms.saturating_sub(self.audio_delay_ms)
            * u64::from(audio.sample_rate)
            / 1000) as usize
            * channels;
        if start >= audio.samples.len() {
            return Ok(());
        }
        let silence = (self.audio_delay_ms.saturating_sub(self.position_ms)
            * u64::from(audio.sample_rate)
            / 1000) as usize
            * channels;
        ensure!(
            silence * 2 + audio.samples.len() * 2 <= MEMORY_LIMIT,
            "movie audio delay exceeds memory limit"
        );
        let mut samples = vec![0; silence];
        samples.extend_from_slice(&audio.samples[start..]);
        let stream = Arc::new(AudioStream {
            first_block_frames: (samples.len() / channels).min(1024),
            sound: Sound {
                sample_rate: audio.sample_rate,
                channels: audio.channels,
                samples,
            },
            loop_start_frame: 0,
            loop_range: None,
            volume: StreamVolume::default(),
        });
        stream.volume.set_percent(self.volume)?;
        host.play_stream(AUDIO_HANDLE + id, stream.clone(), 0)?;
        self.active_audio = Some(stream);
        Ok(())
    }
    fn update(
        &mut self,
        id: u32,
        now: u32,
        resources: &mut Resources,
        host: &mut impl Host,
    ) -> Result<()> {
        if self.state != PLAYING {
            return Ok(());
        }
        self.position_ms += u64::from(now.wrapping_sub(self.clock_ms));
        self.clock_ms = now;
        if let Some(frame) = self.video.frame_at(self.position_ms * 1000)? {
            let mut rgba = vec![0; frame.width * frame.height * 4];
            frame_to_rgba_bt601_limited(&frame, &mut rgba);
            let frame = Surface {
                width: frame.width as u32,
                height: frame.height as u32,
                rgba,
            };
            match self.output {
                MovieOutput::Legacy => {
                    resources.write_movie_frame(self.surface, self.rect, &frame)?;
                    if self.surface == 0 {
                        let [width, height] = resources.surface_dimensions(0)?;
                        let rect = [0, 0, width, height];
                        resources.commit_display(rect);
                        invalidate(host, rect)?;
                    }
                }
                MovieOutput::DirectShow {
                    direct_surface,
                    target,
                } => {
                    let auto_target = direct_surface
                        .map(|s| (s, target.map_or([0, 0], |(_, p)| p)))
                        .or(target);
                    if let Some((target_surface, pos)) = auto_target {
                        let rect = [
                            pos[0],
                            pos[1],
                            pos[0].saturating_add(frame.width as i32),
                            pos[1].saturating_add(frame.height as i32),
                        ];
                        resources.write_movie_frame(
                            target_surface,
                            [pos[0], pos[1], frame.width as i32, frame.height as i32],
                            &frame,
                        )?;
                        if target_surface == 0 {
                            resources.commit_display(rect);
                            invalidate(host, rect)?;
                        }
                    }
                }
            }
            self.last_frame = Some(frame);
        }
        if self.video.finished(self.position_ms * 1000) && self.position_ms >= self.audio_end_ms() {
            self.stop_audio(id, host)?;
            if self.looping {
                let duration = self
                    .video
                    .end_us
                    .div_ceil(1000)
                    .max(self.audio_end_ms())
                    .max(1);
                self.loops = self
                    .loops
                    .wrapping_add((self.position_ms / duration) as u32);
                self.position_ms %= duration;
                self.rewind_video();
                self.start_audio(id, host)?;
                self.update(id, now, resources, host)?;
            } else {
                self.state = STOPPED;
            }
        }
        Ok(())
    }
}

fn invalidate(host: &mut impl Host, rect: [i32; 4]) -> Result<()> {
    host.respond(&PlatformRequest::InvalidateRect { rect })?;
    Ok(())
}

#[derive(Default)]
pub struct Movies {
    slots: BTreeMap<u32, Movie>,
}
impl Movies {
    /// Return the next frame or playback completion delay for active movies.
    pub fn next_wake_delay_ms(&self, now: u32) -> Option<u32> {
        self.slots
            .values()
            .filter(|movie| movie.state == PLAYING)
            .map(|movie| {
                let position = movie.position_ms + u64::from(now.wrapping_sub(movie.clock_ms));
                let deadline = movie.video.next.as_ref().map_or_else(
                    || movie.video.end_us.div_ceil(1000).max(movie.audio_end_ms()),
                    |(time, _)| time.div_ceil(1000),
                );
                deadline.saturating_sub(position).min(u64::from(u32::MAX)) as u32
            })
            .min()
    }
    pub fn update(&mut self, host: &mut impl Host, resources: &mut Resources) -> Result<()> {
        if !self.slots.values().any(|m| m.state == PLAYING) {
            return Ok(());
        }
        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
        for (&id, movie) in &mut self.slots {
            movie.update(id, now, resources, host)?;
        }
        Ok(())
    }
    pub fn dimensions(&self, id: u32) -> Result<[i32; 2]> {
        Ok(self
            .slots
            .get(&id)
            .context("unknown movie slot")?
            .dimensions
            .map(|v| v as i32))
    }
    pub fn stop_all(&mut self, host: &mut impl Host) -> Result<()> {
        for (&id, movie) in &mut self.slots {
            movie.stop_audio(id, host)?;
        }
        self.slots.clear();
        Ok(())
    }
    pub fn open(
        &mut self,
        id: u32,
        command: &MovieCommand,
        bytes: Vec<u8>,
        resources: &mut Resources,
        host: &mut impl Host,
    ) -> Result<u32> {
        let MovieCommand::Open {
            name,
            flags,
            surface,
            play,
        } = command
        else {
            anyhow::bail!("expected movie open command");
        };
        ensure!(id < 32, "movie slot out of bounds");
        if id >= 16 && name.is_empty() && bytes.is_empty() {
            let existing = self
                .slots
                .get_mut(&id)
                .context("unknown direct movie slot")?;
            if *flags != u32::MAX {
                existing.looping = (*flags & 1) != 0;
                if let MovieOutput::DirectShow { direct_surface, .. } = &mut existing.output {
                    *direct_surface =
                        (*flags & 0x8000_0000 != 0 && *surface != u32::MAX).then_some(*surface);
                }
            }
            existing.loops = 0;
            if *play {
                return self.command(id, &MovieCommand::Play, resources, host);
            }
            return Ok(1);
        }
        let target_surface = if *surface == u32::MAX { 0 } else { *surface };
        ensure!(
            resources.surface_memory(target_surface).is_some(),
            "missing movie surface {target_surface}"
        );
        let preserved_loop = self.slots.get(&id).is_some_and(|old| old.looping);
        let effective_flags = match (id >= 16, *flags) {
            (_, u32::MAX) => u32::from(preserved_loop),
            (true, f) => f & 1,
            (false, f) => f,
        };
        let mut movie = Movie::open(bytes, target_surface, effective_flags)?;
        movie.output = if id >= 16 {
            MovieOutput::DirectShow {
                direct_surface: (*flags != u32::MAX
                    && (*flags & 0x8000_0000) != 0
                    && *surface != u32::MAX)
                    .then_some(*surface),
                target: None,
            }
        } else {
            MovieOutput::Legacy
        };
        let resident: usize = self
            .slots
            .iter()
            .filter(|(slot, _)| **slot != id)
            .map(|(_, m)| m.resident())
            .sum();
        ensure!(
            resident + movie.resident() <= MEMORY_LIMIT,
            "movie slots exceed 256 MiB"
        );
        if let Some(old) = self.slots.get_mut(&id) {
            old.stop_audio(id, host)?;
        }
        self.slots.insert(id, movie);
        if *play {
            return self.command(id, &MovieCommand::Play, resources, host);
        }
        Ok(1)
    }
    pub fn command(
        &mut self,
        id: u32,
        command: &MovieCommand,
        resources: &mut Resources,
        host: &mut impl Host,
    ) -> Result<u32> {
        ensure!(id < 32, "movie slot out of bounds");
        if matches!(command, MovieCommand::Close) {
            if let Some(movie) = self.slots.get_mut(&id) {
                movie.stop_audio(id, host)?;
            }
            self.slots.remove(&id);
            return Ok(1);
        }
        if id >= 16 && !self.slots.contains_key(&id) {
            return match command {
                MovieCommand::Status => Ok(STOPPED),
                MovieCommand::Position | MovieCommand::LoopCount => Ok(u32::MAX),
                MovieCommand::Volume => Ok(0),
                _ => Ok(1),
            };
        }
        let movie = self.slots.get_mut(&id).context("unknown movie slot")?;
        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
        movie.update(id, now, resources, host)?;
        match command {
            MovieCommand::DrawToSurface { surface, position } => {
                if let MovieOutput::DirectShow {
                    direct_surface,
                    target,
                } = &mut movie.output
                {
                    *target = (*surface != u32::MAX).then_some((*surface, *position));
                    if let Some((surf, pos)) = *target
                        && matches!(movie.state, PLAYING | PAUSED)
                        && let Some(frame) = &movie.last_frame
                    {
                        let dst = direct_surface.unwrap_or(surf);
                        resources.write_movie_frame(
                            dst,
                            [pos[0], pos[1], frame.width as i32, frame.height as i32],
                            frame,
                        )?;
                    }
                }
            }
            MovieCommand::SetTarget { surface, position } => {
                if let MovieOutput::DirectShow { target, .. } = &mut movie.output {
                    *target = (*surface != u32::MAX).then_some((*surface, *position));
                }
            }
            MovieCommand::WaitFrame => {
                if let MovieOutput::DirectShow {
                    direct_surface,
                    target: Some((surface, position)),
                } = movie.output
                    && matches!(movie.state, PLAYING | PAUSED)
                    && let Some(frame) = &movie.last_frame
                {
                    let dst = direct_surface.unwrap_or(surface);
                    resources.write_movie_frame(
                        dst,
                        [
                            position[0],
                            position[1],
                            frame.width as i32,
                            frame.height as i32,
                        ],
                        frame,
                    )?;
                }
            }
            MovieCommand::Close => unreachable!(),
            MovieCommand::Stop => {
                movie.stop_audio(id, host)?;
                movie.state = STOPPED;
                movie.loops = u32::MAX;
            }
            MovieCommand::Pause => {
                if movie.state == PLAYING {
                    movie.stop_audio(id, host)?;
                    movie.state = PAUSED;
                }
            }
            MovieCommand::Play => {
                if movie.state != PLAYING {
                    if movie.state == STOPPED {
                        movie.position_ms = 0;
                        movie.rewind_video();
                    }
                    movie.start_audio(id, host)?;
                    movie.clock_ms = host.respond(&PlatformRequest::ClockMilliseconds)?;
                    movie.state = PLAYING;
                    movie.update(id, movie.clock_ms, resources, host)?;
                }
            }
            MovieCommand::Status => return Ok(movie.state),
            MovieCommand::Position => {
                return Ok(if movie.state == STOPPED {
                    u32::MAX
                } else {
                    movie.position_ms as u32
                });
            }
            MovieCommand::Seek { milliseconds } => {
                if movie.state != STOPPED {
                    movie.position_ms = u64::from(*milliseconds);
                    movie.rewind_video();
                    if movie.state == PLAYING {
                        movie.start_audio(id, host)?;
                        movie.clock_ms = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        movie.update(id, movie.clock_ms, resources, host)?;
                    }
                }
            }
            MovieCommand::LoopCount => return Ok(movie.loops),
            MovieCommand::Rect { rect } => {
                ensure!(
                    (0..=16384).contains(&rect[2]) && (0..=16384).contains(&rect[3]),
                    "invalid movie rectangle"
                );
                movie.rect = *rect;
            }
            MovieCommand::Update { present } => {
                if *present {
                    let source = resources
                        .surface_memory(movie.surface)
                        .context("missing movie source")?;
                    let destination = resources
                        .surface_memory(0)
                        .context("missing movie display")?;
                    if movie
                        .last_presentation
                        .as_ref()
                        .is_some_and(|stamp| stamp.matches(movie.rect, &source, &destination))
                    {
                        return Ok(1);
                    }
                    let [x, y, w, h] = movie.rect;
                    resources.present_movie(&SurfaceStretch {
                        destination: SurfacePoint { id: 0, x, y },
                        destination_size: [w, h],
                        source: SurfacePoint {
                            id: movie.surface,
                            x: 0,
                            y: 0,
                        },
                        source_size: resources.surface_dimensions(movie.surface)?,
                        mode: 0xcc0020,
                    })?;
                    let rect = [x, y, x.saturating_add(w), y.saturating_add(h)];
                    resources.commit_display(rect);
                    invalidate(host, rect)?;
                    movie.last_presentation = Some(PresentationStamp {
                        rect: movie.rect,
                        source_revision: source.revision(),
                        destination_revision: destination.revision(),
                        source,
                        destination,
                    });
                }
            }
            MovieCommand::Volume => return Ok(movie.volume),
            MovieCommand::SetVolume { percent } => {
                ensure!(*percent <= 100, "movie volume exceeds 100");
                movie.volume = *percent;
                if let Some(audio) = &movie.active_audio {
                    audio.volume.set_percent(*percent)?;
                }
            }
            MovieCommand::Dimensions | MovieCommand::Open { .. } => unreachable!(),
        }
        Ok(1)
    }
}
