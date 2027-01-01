//! Shared scenario execution and resource handling for traces and native hosts.
use crate::{
    main_loop::MainLoop,
    resources::{AudioStream, Resources, Sound, Surface},
};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use shiinario_assets::project::Project;
use shiinario_scenario::{BinaryVm, Event, MovieCommand, PlatformRequest, SoundCommand};
use std::sync::Arc;

pub trait Host {
    fn available(&self) -> bool {
        true
    }
    fn simulated(&self) -> bool;
    fn calendar(&mut self, time: bool) -> Result<[u32; 4]> {
        crate::calendar::local(time)
    }
    fn poll(&mut self) -> Result<()>;
    fn respond(&mut self, request: &PlatformRequest) -> Result<u32>;
    fn window_text(&mut self, _window: u32, _capacity: u32) -> Result<Vec<u8>> {
        bail!("host does not support window text")
    }
    fn message_box(&mut self, text: &str, title: &str, flags: u32) -> Result<Option<u32>> {
        self.respond(&PlatformRequest::MessageBox {
            text: text.into(),
            title: title.into(),
            flags,
        })
        .map(Some)
    }
    fn point(&mut self, request: &PlatformRequest) -> Result<[i32; 2]>;
    fn mouse_mapping(&mut self, _value: u32) {}
    fn take_window_messages(&mut self) -> Vec<[u32; 3]> {
        Vec::new()
    }
    fn install_sound(&mut self, id: u32, sound: Arc<Sound>) -> Result<()>;
    fn sound_command(&mut self, id: u32, command: &SoundCommand) -> Result<u32>;
    fn pause_stream(&mut self, _handle: u32, _paused: bool) -> Result<()> {
        bail!("host does not support stream pause")
    }
    fn stop_stream(&mut self, handle: u32) -> Result<()>;
    fn fade_stream(&mut self, handle: u32, interval: u32, step: i32, target: u32) -> Result<()>;
    fn play_stream(&mut self, handle: u32, stream: Arc<AudioStream>, flags: u32) -> Result<()>;
}

/// A session resumes until one event completes or a timer blocks execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Runnable,
    Waiting { epoch: u32, duration: u32 },
    Ended,
}

/// Input wakes may run before a timer expires to deliver window messages.
#[derive(Clone, Copy, Debug)]
pub enum Wake {
    Deadline(u32),
    Input,
}

pub struct Session {
    vm: BinaryVm,
    resources: Resources,
    movies: crate::movie::Movies,
    state: SessionState,
    main_loop: Option<MainLoop>,
    window_timers: std::collections::BTreeMap<u32, (u32, u32)>,
    control_repeat: crate::input::ControlRepeat,
    control_wait_released: bool,
    scan_repeats: std::collections::BTreeMap<u32, crate::input::ControlRepeat>,
    input_settings: crate::input::InputSettings,
    frame_fade: Option<(u32, u32)>,
    rect_crossfade: Option<(u32, u32)>,
    stream_clocks: std::collections::BTreeMap<u32, (u32, u32, Option<u32>)>,
    emit_surface_digests: bool,
}

/// Precondition: `project` contains the resolved game archives.
/// Postcondition: return an unambiguous story encoding, or the CP932 default.
/// Inspect at most 16 eligible entries. Optional probe failures do not block startup.
fn initial_text_encoding(project: &Project) -> shiinario_scenario::TextEncoding {
    project
        .archives
        .iter()
        .flat_map(|archive| &archive.entries)
        .filter(|entry| {
            entry.name.to_ascii_lowercase().ends_with(".txt")
                && entry.unpacked_size.max(entry.size) <= 1024 * 1024
        })
        .take(16)
        .find_map(|entry| {
            project
                .read(&entry.name)
                .ok()
                .and_then(|bytes| shiinario_scenario::TextEncoding::detect_unambiguous(&bytes))
        })
        .unwrap_or_default()
}

impl Session {
    pub fn new(project: &Project, name: &str) -> Result<Self> {
        let input_settings = crate::input::InputSettings::from_values(&project.config.values)?;
        let mut vm = BinaryVm::with_version(name, project.read(name)?, project.config.version)?;
        // Titles can precede the first story load.
        vm.set_text_encoding(initial_text_encoding(project));
        vm.set_viewport(project.config.viewport);
        if let Some(value) = project.config.values.get("background") {
            let value: i32 = value.parse().context("invalid Background configuration")?;
            if value != -1 {
                vm.set_background_mode(value as u32);
            }
        }
        if let Some(value) = project.config.values.get("turbo") {
            let value: i32 = value.parse().context("invalid Turbo configuration")?;
            if value != -1 {
                vm.set_dispatch_quantum((value as u32).max(1))?;
            }
        }
        Ok(Self {
            vm,
            resources: Resources::for_project(project)?,
            movies: Default::default(),
            state: SessionState::Runnable,
            main_loop: Some(MainLoop::new()),
            window_timers: Default::default(),
            control_repeat: input_settings.repeat(),
            control_wait_released: false,
            scan_repeats: Default::default(),
            input_settings,
            frame_fade: None,
            rect_crossfade: None,
            stream_clocks: Default::default(),
            emit_surface_digests: false,
        })
    }
    pub fn set_emit_surface_digests(&mut self, enabled: bool) {
        self.emit_surface_digests = enabled;
    }
    pub fn surface(&self, id: u32) -> Option<Surface> {
        self.resources.surface(id)
    }
    pub fn display(&self) -> Option<&Surface> {
        self.resources.display()
    }
    pub fn location(&self) -> shiinario_scenario::Location {
        self.vm.location()
    }
    pub fn scenario_buffers(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.vm.scenario_buffers()
    }
    pub fn digests(&self, mut emit: impl FnMut(&Event) -> Result<()>) -> Result<()> {
        for (name, data) in self.vm.scenario_buffers() {
            emit(&Event::ScenarioDigest {
                name: name.to_owned(),
                sha256: base16ct::lower::encode_string(&Sha256::digest(data)),
            })?;
        }
        Ok(())
    }
    /// Resume the session without changing the VM's task order or quantum.
    pub fn resume(
        &mut self,
        project: &Project,
        host: &mut impl Host,
        emit: impl FnMut(&Event) -> Result<()>,
    ) -> Result<SessionState> {
        self.step(project, host, emit)?;
        Ok(self.state)
    }
    /// Resume the main coroutine until a timer, execution budget or end yields.
    /// Check the host's time budget after each runnable event.
    /// Deadline wakes leave the VM untouched until a script or movie is due.
    pub fn resume_main(
        &mut self,
        project: &Project,
        host: &mut impl Host,
        wake: Wake,
        mut emit: impl FnMut(&Event) -> Result<()>,
        budget_expired: impl FnMut() -> bool,
    ) -> Result<SessionState> {
        if self.state == SessionState::Ended {
            return Ok(SessionState::Ended);
        }
        let release_waiter = match wake {
            Wake::Input => true,
            Wake::Deadline(now) => self.execution_delay_ms(now) == Some(0),
        };
        if !release_waiter && !self.main_loop.as_ref().is_some_and(MainLoop::is_notified) {
            return Ok(self.state);
        }
        let mut main_loop = self.main_loop.take().context("missing main coroutine")?;
        let result = main_loop.resume(
            release_waiter,
            || self.resume(project, host, &mut emit),
            budget_expired,
        );
        self.main_loop = Some(main_loop);
        result
    }
    /// Connect ready async tasks to a native proxy or a browser worker wake.
    pub fn set_wake_callback(&self, callback: impl Fn() + Send + Sync + 'static) {
        if let Some(main_loop) = &self.main_loop {
            main_loop.set_wake_callback(callback);
        }
    }
    /// Return the delay until a ready task or script/movie deadline needs work.
    /// The clock uses the host's wrapping u32 millisecond time.
    /// Input loops remain runnable because bytecode can inspect shared state.
    pub fn next_wake_delay_ms(&self, now: u32) -> Option<u32> {
        if self.state != SessionState::Ended
            && self.main_loop.as_ref().is_some_and(MainLoop::is_notified)
        {
            return Some(0);
        }
        self.execution_delay_ms(now)
    }
    fn execution_delay_ms(&self, now: u32) -> Option<u32> {
        match self.state {
            SessionState::Runnable => Some(0),
            SessionState::Waiting { epoch, duration } => {
                let delay = self
                    .window_timers
                    .values()
                    .map(|&(epoch, period)| period.saturating_sub(now.wrapping_sub(epoch)))
                    .fold(duration.saturating_sub(now.wrapping_sub(epoch)), u32::min);
                Some(
                    self.movies
                        .next_wake_delay_ms(now)
                        .map_or(delay, |movie| delay.min(movie)),
                )
            }
            SessionState::Ended => None,
        }
    }
    /// Execute one scheduler event. False means the game has ended.
    pub fn step(
        &mut self,
        project: &Project,
        host: &mut impl Host,
        mut emit: impl FnMut(&Event) -> Result<()>,
    ) -> Result<bool> {
        self.state = SessionState::Runnable;
        let vm = &mut self.vm;
        if !self.window_timers.is_empty() {
            let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
            for (&id, (epoch, period)) in &mut self.window_timers {
                if now.wrapping_sub(*epoch) >= *period {
                    *epoch = now;
                    vm.window_message(0x113, id, 0);
                }
            }
        }
        for [message, wparam, lparam] in host.take_window_messages() {
            vm.window_message(message, wparam, lparam);
        }
        let resources = &mut self.resources;
        let event = match vm.scheduled_step() {
            Ok(event) => event,
            Err(error) => {
                for (name, data) in vm.scenario_buffers() {
                    emit(&Event::ScenarioDigest {
                        name: name.to_owned(),
                        sha256: base16ct::lower::encode_string(&Sha256::digest(data)),
                    })?;
                }
                return Err(error);
            }
        };
        if let Event::MouseButtonMapping { value, .. } = &event {
            host.mouse_mapping(*value);
        }
        emit(&event)?;
        // InvalidateRect queues damage. Native 413160 dispatches paints only
        // in message mode. Explicit 0034 and UpdateWindow also dispatch paints.
        // Host execution budgets can end inside a composition, so they must
        // retain the last painted frame until one of these script boundaries.
        let paint = (event == Event::SchedulerPoll && vm.message_pump_enabled())
            || matches!(
                &event,
                Event::Platform {
                    request: PlatformRequest::PumpMessages | PlatformRequest::UpdateWindow,
                    ..
                }
            );
        if paint && let Some(rect) = resources.paint_display() {
            host.respond(&PlatformRequest::InvalidateRect { rect })?;
        }
        if matches!(event, Event::TextTick { .. })
            && let Some(rect) = resources.commit_text_display()
        {
            // Updating the retained pixels alone does not schedule a native
            // redraw or a browser frame. Notify the host just as the original
            // glyph renderer's InvalidateRect call does.
            host.respond(&PlatformRequest::InvalidateRect { rect })?;
        }
        match event {
            Event::SchedulerPoll => {
                if !host.available() {
                    bail!(
                        "scheduler requires a platform host; use --simulate-platform for a synthetic host"
                    );
                }
                host.poll()?;
                self.movies.update(host, resources)?;
                vm.respond(1)?;
                emit(&Event::PlatformReply {
                    value: 1,
                    simulated: host.simulated(),
                })?;
                Ok(true)
            }
            Event::ArchiveSearchPath { name, .. } => {
                resources.register_archive(&name);
                Ok(true)
            }
            Event::ArchiveSearchPathRemoved { name, .. } => {
                resources.unregister_archive(&name);
                Ok(true)
            }
            Event::End => {
                self.movies.stop_all(host)?;
                self.state = SessionState::Ended;
                Ok(false)
            }
            Event::Platform { location, request } => {
                match &request {
                    PlatformRequest::ModuleFileName { .. } => {
                        let executable = shiinario_assets::engine_executable(&project.root)?;
                        let relative = executable
                            .strip_prefix(&project.root)?
                            .to_str()
                            .context("module filename is not UTF-8")?
                            .replace('/', "\\");
                        let (bytes, _, bad) = encoding_rs::SHIFT_JIS.encode(&relative);
                        ensure!(!bad, "module filename cannot use CP932");
                        vm.respond_bytes(&bytes)?;
                        emit(&Event::PlatformBytesReply {
                            bytes: bytes.into_owned(),
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::EngineIntegrity => {
                        let value = shiinario_assets::engine_integrity(&project.root)?;
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: false,
                        })?;
                    }
                    _ if !host.available() => bail!(
                        "{}:{:#x}: platform reply required: {request:?}; use --simulate-platform for a synthetic host",
                        location.scenario,
                        location.offset
                    ),
                    PlatformRequest::PostWindowMessage {
                        window,
                        message,
                        wparam,
                        lparam,
                    } => {
                        ensure!(
                            *window == 0 && *message == 0x10,
                            "unsupported posted window message: {request:?}"
                        );
                        // Queue WM_CLOSE so a registered window procedure can consume
                        // it. An unhandled close ends the session via its normal path.
                        vm.window_message(*message, *wparam, *lparam);
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::CursorPosition
                    | PlatformRequest::MapCursor { .. }
                    | PlatformRequest::MouseButtons
                    | PlatformRequest::ReadJoystick => {
                        let point = host.point(&request)?;
                        vm.respond_point(point)?;
                        emit(&Event::PointReply {
                            point,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::Movie { id, command }
                    | PlatformRequest::DirectMovie { id, command } => {
                        let id = *id
                            + if matches!(request, PlatformRequest::DirectMovie { .. }) {
                                16
                            } else {
                                0
                            };
                        match command {
                            MovieCommand::Dimensions => {
                                let point = self.movies.dimensions(id)?;
                                vm.respond_point(point)?;
                                emit(&Event::PointReply {
                                    point,
                                    simulated: false,
                                })?;
                            }
                            _ => {
                                let value = match command {
                                    MovieCommand::Open { name, .. } => {
                                        let bytes = if name.is_empty() {
                                            Vec::new()
                                        } else {
                                            project.read(name)?
                                        };
                                        self.movies.open(id, command, bytes, resources, host)
                                    }
                                    _ => self.movies.command(id, command, resources, host),
                                }
                                .with_context(|| {
                                    format!(
                                        "{}:{:#x}: movie slot {id}: {command:?}",
                                        location.scenario, location.offset
                                    )
                                })?;
                                vm.respond(value)?;
                                emit(&Event::PlatformReply {
                                    value,
                                    simulated: host.simulated(),
                                })?;
                            }
                        }
                    }
                    PlatformRequest::PlayMovies { ids } => {
                        for id in ids {
                            self.movies
                                .command(*id, &MovieCommand::Play, resources, host)?;
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::PlayDirectMovies { ids } => {
                        for id in ids {
                            self.movies
                                .command(*id + 16, &MovieCommand::Play, resources, host)?;
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::DirectShowAvailable => {
                        // DirectShow sample-grabber movie pipeline (05C9-05D8) is backed by Movies.
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::ReadRepeatedControls => {
                        let mask = host.respond(&PlatformRequest::ReadMergedControls)?;
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        let value = self.control_repeat.query(mask, now);
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::ReadRepeatedScanKey { scan } => {
                        let mask = host.respond(&PlatformRequest::ReadScanKey { scan: *scan })?;
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        let value = self
                            .scan_repeats
                            .entry(*scan)
                            .or_insert_with(|| self.input_settings.repeat())
                            .query(mask, now);
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::ImageOrigin { id, frame } => {
                        let [x, y, _, _] = resources.image_bounds(*id, *frame)?;
                        vm.respond_point([x, y])?;
                        emit(&Event::PointReply {
                            point: [x, y],
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::ImageBounds { id, frame } => {
                        let bounds = resources.image_bounds(*id, *frame).with_context(|| {
                            format!("{}:{:#x}: image bounds", location.scenario, location.offset)
                        })?;
                        vm.respond_image_bounds(bounds)?;
                        emit(&Event::ImageBoundsReply { bounds })?;
                    }
                    PlatformRequest::ImageStride { image, frame } => {
                        let value = resources.image_stride(*image, *frame)?;
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::ImagePixels {
                        image,
                        frame,
                        position,
                    } => {
                        let (memory, offset) = resources.image_pixels(*image, *frame, *position)?;
                        let value = vm.respond_image_pixels(memory, offset)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::WindowText { window, capacity } => {
                        let bytes = host.window_text(*window, *capacity)?;
                        vm.respond_bytes(&bytes)?;
                        emit(&Event::PlatformReply {
                            value: bytes.len() as u32,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::FadeFrame { from, to, duration } => {
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        let (epoch, _) = *self.frame_fade.get_or_insert((now, *duration));
                        let elapsed = now.wrapping_sub(epoch).min(*duration);
                        let level = if *duration == 0 {
                            *to
                        } else {
                            (i64::from(*from)
                                + (i64::from(*to) - i64::from(*from)) * i64::from(elapsed)
                                    / i64::from(*duration)) as u32
                        };
                        resources.fade_frame(level)?;
                        host.respond(&PlatformRequest::UpdateWindow)?;
                        host.poll()?;
                        self.movies.update(host, resources)?;
                        let completed = elapsed == *duration;
                        vm.respond(u32::from(completed))?;
                        if completed {
                            self.frame_fade = None;
                        } else {
                            self.state = SessionState::Waiting {
                                epoch: now,
                                duration: (duration - elapsed).min(16),
                            };
                        }
                        emit(&Event::PlatformReply {
                            value: u32::from(completed),
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::CrossfadeRect(op) => {
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        let (epoch, _) = *self.rect_crossfade.get_or_insert((now, op.duration_ms));
                        let elapsed = now.wrapping_sub(epoch).min(op.duration_ms);
                        let t = if op.duration_ms == 0 || elapsed >= op.duration_ms {
                            255
                        } else {
                            (u64::from(elapsed) * 255 / u64::from(op.duration_ms)) as u32
                        };
                        resources.crossfade_rect(op, t)?;
                        let rect = [
                            op.destination[0],
                            op.destination[1],
                            op.destination[0].saturating_add(op.size[0]),
                            op.destination[1].saturating_add(op.size[1]),
                        ];
                        host.respond(&PlatformRequest::InvalidateRect { rect })?;
                        host.poll()?;
                        self.movies.update(host, resources)?;
                        let completed = t >= 255;
                        vm.respond(u32::from(completed))?;
                        if completed {
                            self.rect_crossfade = None;
                        } else {
                            self.state = SessionState::Waiting {
                                epoch: now,
                                duration: (op.duration_ms - elapsed).min(16),
                            };
                        }
                        emit(&Event::PlatformReply {
                            value: u32::from(completed),
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::SurfacePixels { id } => {
                        let address = vm.respond_surface_pixels(resources.surface_memory(*id))?;
                        emit(&Event::PlatformReply {
                            value: address,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::BindImageMemory { id, address } => {
                        let memory = vm.share_allocation(*address)?;
                        resources.bind_image_memory(*id, *address, memory)?;
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::LoadSoundMemory { id, address, flags } => {
                        resources.load_sound(*id, &vm.allocation_bytes(*address)?, *flags)?;
                        host.install_sound(
                            *id,
                            resources
                                .sound_buffer(*id)
                                .context("loaded sound missing")?,
                        )?;
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::CreateAudioStream { address, flags } => {
                        let handle = resources
                            .create_audio_stream(&vm.allocation_bytes(*address)?, *flags)
                            .with_context(|| {
                                format!(
                                    "{}:{:#x}: create audio stream",
                                    location.scenario, location.offset
                                )
                            })?;
                        vm.respond(handle)?;
                        emit(&Event::PlatformReply {
                            value: handle,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::FadeAudioStream {
                        handle,
                        interval,
                        step,
                        target,
                    } => {
                        if *handle != 0 {
                            resources
                                .audio_stream(*handle)
                                .context("unknown audio stream in fade")?;
                            host.fade_stream(*handle, *interval, *step, *target)?;
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::SetAudioStreamVolume { handle, percent } => {
                        if *handle != 0 {
                            resources
                                .audio_stream(*handle)
                                .with_context(|| {
                                    format!(
                                        "{}:{:#x}: unknown audio stream handle {handle:#x}",
                                        location.scenario, location.offset
                                    )
                                })?
                                .volume
                                .set_percent(*percent)?;
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::ReleaseAudio => {
                        host.respond(&request)?;
                        resources.release_sounds();
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::Sound { id, command } => {
                        let value = host.sound_command(*id, command).with_context(|| {
                            format!(
                                "{}:{:#x}: sound slot {id}: {command:?}",
                                location.scenario, location.offset
                            )
                        })?;
                        if matches!(command, SoundCommand::Release) {
                            resources.release_sound(*id);
                        }
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::EnumerateFonts { charset } => {
                        let value =
                            vm.respond_font_names(&crate::text_render::font_names(*charset)?)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::PauseAudioStream { handle, paused } => {
                        if *handle != 0 {
                            resources
                                .audio_stream(*handle)
                                .context("unknown audio stream in pause")?;
                            host.pause_stream(*handle, *paused)?;
                            let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                            if let Some((_, paused_total, paused_at)) =
                                self.stream_clocks.get_mut(handle)
                            {
                                if *paused {
                                    if paused_at.is_none() {
                                        *paused_at = Some(now);
                                    }
                                } else if let Some(since) = paused_at.take() {
                                    *paused_total =
                                        paused_total.wrapping_add(now.wrapping_sub(since));
                                }
                            }
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::GetAudioStreamElapsed { handle } => {
                        let elapsed = if *handle == 0 || resources.audio_stream(*handle).is_none() {
                            u32::MAX
                        } else if let Some(&(played_at, paused_total, paused_at)) =
                            self.stream_clocks.get(handle)
                        {
                            let now = match paused_at {
                                Some(at) => at,
                                None => host.respond(&PlatformRequest::ClockMilliseconds)?,
                            };
                            now.wrapping_sub(played_at).wrapping_sub(paused_total)
                        } else {
                            0
                        };
                        vm.respond(elapsed)?;
                        emit(&Event::PlatformReply {
                            value: elapsed,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::WaitControl { mask } => {
                        host.poll()?;
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        let controls = host.respond(&PlatformRequest::ReadMergedControls)?;
                        let repeated = self.control_repeat.query(controls, now);
                        let ready = self.control_wait_released && repeated & mask != 0;
                        self.control_wait_released =
                            !ready && (self.control_wait_released || repeated == 0);
                        vm.respond(u32::from(ready))?;
                        if !ready {
                            self.state = SessionState::Waiting {
                                epoch: now,
                                duration: 10,
                            };
                        }
                        emit(&Event::PlatformReply {
                            value: u32::from(ready),
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::StopAudioStream { handle }
                    | PlatformRequest::ReleaseAudioStream { handle } => {
                        if *handle != 0 {
                            resources.audio_stream(*handle).with_context(|| {
                                format!(
                                    "{}:{:#x}: unknown audio stream handle {handle:#x}",
                                    location.scenario, location.offset
                                )
                            })?;
                            host.stop_stream(*handle).with_context(|| {
                                format!(
                                    "{}:{:#x}: stop audio stream",
                                    location.scenario, location.offset
                                )
                            })?;
                        }
                        if matches!(request, PlatformRequest::ReleaseAudioStream { .. }) {
                            resources.release_audio_stream(*handle)?;
                            self.stream_clocks.remove(handle);
                        } else if *handle != 0 {
                            self.stream_clocks.remove(handle);
                        }
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::PlayAudioStream { handle, flags } => {
                        let stream = resources
                            .audio_stream(*handle)
                            .context("unknown audio stream handle")?;
                        host.play_stream(*handle, stream.clone(), *flags)
                            .with_context(|| {
                                format!(
                                    "{}:{:#x}: play audio stream",
                                    location.scenario, location.offset
                                )
                            })?;
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        self.stream_clocks.insert(*handle, (now, 0, None));
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::LocalCalendar { time } => {
                        vm.respond_calendar(host.calendar(*time)?)?;
                    }
                    PlatformRequest::OpenFile { name, access } => {
                        vm.respond_file_open(resources.open_file(project, name, *access)?)?;
                    }
                    PlatformRequest::ReadFile { handle, length, .. } => {
                        vm.respond_file_read(&resources.read_file(*handle, *length)?)?;
                    }
                    PlatformRequest::WriteFileHandle { handle, .. } => {
                        let count = resources.write_file_handle(
                            project,
                            *handle,
                            vm.file_write_bytes()?,
                            host.simulated(),
                        )?;
                        vm.respond(count)?;
                    }
                    PlatformRequest::CloseFile { handle } => {
                        resources.close_file(*handle)?;
                        vm.respond(1)?;
                    }
                    PlatformRequest::SeekFile {
                        handle,
                        distance,
                        origin,
                    } => {
                        vm.respond(resources.seek_file(*handle, *distance, *origin)?)?;
                    }
                    PlatformRequest::ReadFlags { name, .. } => {
                        vm.respond_flags(&resources.read_file_contents(project, name)?)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::WriteFlags { name, .. } => {
                        resources.write_file(
                            project,
                            name,
                            vm.flag_write_bytes()?,
                            host.simulated(),
                        )?;
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::WriteFile { name, .. } => {
                        resources
                            .write_file(project, name, vm.file_write_bytes()?, host.simulated())
                            .with_context(|| {
                                format!(
                                    "{}:{:#x}: write {name}",
                                    location.scenario, location.offset
                                )
                            })?;
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::AssetSizes { name } => {
                        let sizes = resources.asset_sizes(project, name).with_context(|| {
                            format!(
                                "{}:{:#x}: asset sizes {name}",
                                location.scenario, location.offset
                            )
                        })?;
                        vm.respond_asset_sizes(sizes)?;
                        emit(&Event::AssetSizesReply { sizes })?;
                    }
                    PlatformRequest::ReadAssetInto { name, .. } => {
                        let bytes = resources.read_asset(project, name).with_context(|| {
                            format!(
                                "{}:{:#x}: read asset {name}",
                                location.scenario, location.offset
                            )
                        })?;
                        if name.to_ascii_lowercase().ends_with(".txt") {
                            vm.detect_text_encoding(&bytes);
                        }
                        vm.respond_asset_into(&bytes).with_context(|| {
                            format!(
                                "{}:{:#x}: asset destination",
                                location.scenario, location.offset
                            )
                        })?;
                        emit(&Event::PlatformReply {
                            value: bytes.len() as u32,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::LoadAsset { name }
                    | PlatformRequest::BeginAssetLoad { name } => {
                        let bytes = resources.read_asset(project, name).with_context(|| {
                            format!(
                                "{}:{:#x}: load asset {name}",
                                location.scenario, location.offset
                            )
                        })?;
                        if name.to_ascii_lowercase().ends_with(".txt") {
                            vm.detect_text_encoding(&bytes);
                        }
                        let address = vm.respond_asset(bytes)?;
                        emit(&Event::PlatformReply {
                            value: address,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::LoadScenario { name, .. } => {
                        let bytes = resources.read_asset(project, name).with_context(|| {
                            format!(
                                "{}:{:#x}: load scenario {name}",
                                location.scenario, location.offset
                            )
                        })?;
                        vm.respond_scenario(bytes)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::SetWindowTimer { id, milliseconds } => {
                        let id = if *id == 0 {
                            (1..=256)
                                .find(|id| !self.window_timers.contains_key(id))
                                .context("window timer slots exhausted")?
                        } else {
                            *id
                        };
                        ensure!(
                            self.window_timers.contains_key(&id) || self.window_timers.len() < 256,
                            "window timer slots exhausted"
                        );
                        let now = host.respond(&PlatformRequest::ClockMilliseconds)?;
                        self.window_timers
                            .insert(id, (now, (*milliseconds).clamp(10, 0x7fffffff)));
                        vm.respond(id)?;
                        emit(&Event::PlatformReply {
                            value: id,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::KillWindowTimer { id } => {
                        ensure!(
                            self.window_timers.remove(id).is_some(),
                            "window timer {id} does not exist"
                        );
                        vm.respond(1)?;
                        emit(&Event::PlatformReply {
                            value: 1,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::FindMedia { name } => {
                        let bytes = resources.find_media(project, name)?;
                        vm.respond_bytes(&bytes)?;
                        emit(&Event::PlatformBytesReply {
                            bytes,
                            simulated: false,
                        })?;
                    }
                    PlatformRequest::SetMediaRoot { root } => {
                        resources.select_media(root)?;
                        vm.respond(1)?;
                    }
                    PlatformRequest::ProjectDirectory
                    | PlatformRequest::ReadRegistryString { .. } => {
                        // Registry paths must be nonempty: scripts use an empty value
                        // to detect a missing installation. Keep paths project-relative.
                        let bytes: &[u8] = match &request {
                            PlatformRequest::ReadRegistryString { name, .. }
                                if name.eq_ignore_ascii_case("DataPath")
                                    && project.directory_exists("savedata")? =>
                            {
                                b"savedata\\"
                            }
                            PlatformRequest::ReadRegistryString { .. } => b".\\",
                            _ => &[],
                        };
                        emit(&Event::PlatformBytesReply {
                            bytes: bytes.to_vec(),
                            simulated: host.simulated(),
                        })?;
                        vm.respond_bytes(bytes)?;
                    }
                    PlatformRequest::RegistryValueExists { path, .. } => {
                        let value = u32::from(!path.is_empty());
                        vm.respond(value)?;
                        emit(&Event::PlatformReply {
                            value,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::ReadRegistryValue { .. } => {
                        vm.respond(0)?;
                        emit(&Event::PlatformReply {
                            value: 0,
                            simulated: host.simulated(),
                        })?;
                    }
                    PlatformRequest::MessageBox { text, title, flags } => {
                        match host.message_box(text, title, *flags)? {
                            Some(value) => {
                                vm.respond(value)?;
                                emit(&Event::PlatformReply {
                                    value,
                                    simulated: host.simulated(),
                                })?;
                            }
                            None => {
                                let epoch = host.respond(&PlatformRequest::ClockMilliseconds)?;
                                self.state = SessionState::Waiting {
                                    epoch,
                                    duration: 20,
                                };
                            }
                        }
                    }
                    _ => {
                        let resource_reply =
                            resources.respond(project, &request).with_context(|| {
                                format!(
                                    "{}:{:#x}: resource request {request:?}",
                                    location.scenario, location.offset
                                )
                            })?;
                        // Bulk drawing modifies the working DIB until a queued paint runs.
                        // Text also submits its own glyph rectangles at TextTick, matching
                        // the native text renderer without exposing the rest of the DIB.
                        match &request {
                            PlatformRequest::ClearSurface { id: 0 }
                            | PlatformRequest::RippleSurface(shiinario_scenario::SurfaceRipple {
                                destination: 0,
                                ..
                            }) => {
                                resources.invalidate_display(project.config.viewport.rect());
                            }
                            PlatformRequest::ArithmeticSurface(
                                shiinario_scenario::SurfaceArithmetic { copy, .. },
                            )
                            | PlatformRequest::WaveSurface(shiinario_scenario::SurfaceWave {
                                copy,
                                ..
                            }) if copy.destination.id == 0 => {
                                resources.invalidate_display([
                                    copy.destination.x,
                                    copy.destination.y,
                                    copy.destination.x.saturating_add(copy.size[0]),
                                    copy.destination.y.saturating_add(copy.size[1]),
                                ]);
                            }
                            PlatformRequest::BitBlt { copy, .. }
                            | PlatformRequest::CopySurfaceAndInvalidate(copy)
                                if copy.destination.id == 0 =>
                            {
                                let rect = [
                                    copy.destination.x,
                                    copy.destination.y,
                                    copy.destination
                                        .x
                                        .checked_add(copy.size[0])
                                        .context("screen copy rectangle overflow")?,
                                    copy.destination
                                        .y
                                        .checked_add(copy.size[1])
                                        .context("screen copy rectangle overflow")?,
                                ];
                                resources.invalidate_display(rect);
                            }
                            PlatformRequest::StretchSurface(stretch)
                                if stretch.destination.id == 0 =>
                            {
                                let rect = [
                                    stretch.destination.x,
                                    stretch.destination.y,
                                    stretch
                                        .destination
                                        .x
                                        .checked_add(stretch.destination_size[0])
                                        .context("screen stretch rectangle overflow")?,
                                    stretch
                                        .destination
                                        .y
                                        .checked_add(stretch.destination_size[1])
                                        .context("screen stretch rectangle overflow")?,
                                ];
                                resources.invalidate_display(rect);
                            }
                            PlatformRequest::LoadSound { id, .. } => {
                                host.install_sound(
                                    *id,
                                    resources
                                        .sound_buffer(*id)
                                        .context("loaded sound missing")?,
                                )
                                .with_context(|| {
                                    format!(
                                        "{}:{:#x}: install sound {id}",
                                        location.scenario, location.offset
                                    )
                                })?;
                            }
                            PlatformRequest::DrawImages { id, .. } if self.emit_surface_digests => {
                                let memory = resources
                                    .surface_memory(*id)
                                    .context("draw surface missing")?;
                                let bgr_sha256 = memory.with_bytes(|bytes| {
                                    base16ct::lower::encode_string(&Sha256::digest(bytes))
                                });
                                emit(&Event::SurfaceDigest {
                                    id: *id,
                                    bgr_sha256,
                                })?;
                            }
                            _ => {}
                        }
                        let value = match (resource_reply, &request) {
                            (Some(value), _) => value,
                            (None, PlatformRequest::InvalidateRect { rect }) => {
                                resources.invalidate_display(*rect);
                                1
                            }
                            (None, PlatformRequest::ValidateRect { rect }) => {
                                resources.validate_display(*rect);
                                1
                            }
                            (None, PlatformRequest::FileExists { path }) => {
                                u32::from(resources.file_exists(project, path)?)
                            }
                            (None, PlatformRequest::CreateDirectory { path }) => u32::from(
                                resources.create_directory(project, path, host.simulated())?,
                            ),
                            (None, PlatformRequest::DeleteFile { path }) => {
                                u32::from(resources.delete_file(project, path, host.simulated())?)
                            }
                            (None, PlatformRequest::RenameFile { from, to }) => u32::from(
                                resources.rename_file(project, from, to, host.simulated())?,
                            ),
                            (None, _) => host.respond(&request)?,
                        };
                        // A task can remain in a timer retry without reaching another
                        // scheduler poll. Movie playback must keep advancing during it.
                        if matches!(
                            request,
                            PlatformRequest::WaitTaskTimer { .. } | PlatformRequest::PumpMessages
                        ) {
                            self.movies.update(host, resources)?;
                        }
                        emit(&Event::PlatformReply {
                            value,
                            simulated: resource_reply.is_none() && host.simulated(),
                        })?;
                        vm.respond(value)?;
                        if let PlatformRequest::WaitTaskTimer { epoch, duration } = request
                            && value == 0
                        {
                            self.state = SessionState::Waiting { epoch, duration };
                        }
                    }
                }
                Ok(true)
            }
            _ => Ok(true),
        }
    }
}
