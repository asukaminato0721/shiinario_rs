//! Host-independent project startup and deterministic research traces.
#[cfg(target_os = "android")]
mod android;
pub mod audio;
#[cfg(target_arch = "wasm32")]
mod browser;
mod buffer_audio;
mod calendar;
mod dialog;
mod edit;
pub mod executor;
#[cfg(not(target_arch = "wasm32"))]
mod gamepad;
pub mod input;
mod main_loop;
mod media;
pub mod movie;
#[cfg(not(target_arch = "wasm32"))]
pub mod native;
#[cfg(not(target_arch = "wasm32"))]
mod presentation;
pub mod replay;
pub mod resources;
pub mod session;
mod text_render;
pub mod viewport;
use anyhow::{Result, bail};
use session::Host;
use shiinario_assets::project::Project;
use shiinario_scenario::{Event, Input, PlatformRequest, TextScript, TextVm};
use std::path::Path;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
pub fn boot(project: &Project) -> Result<()> {
    native::run(project, native::Options::default())
}
/// Traces execute the verified SCN or TXT subset and fail at unknown operations.
pub fn trace(
    project: &Project,
    name: &str,
    max_steps: usize,
    emit: impl FnMut(&Event) -> Result<()>,
) -> Result<()> {
    trace_with_platform(project, name, max_steps, false, emit)
}

/// Simulated platform replies are opt-in and appear explicitly in the trace.
/// They establish interpreter control flow, not an original-engine UI match.
pub fn trace_with_platform(
    project: &Project,
    name: &str,
    max_steps: usize,
    simulate_platform: bool,
    emit: impl FnMut(&Event) -> Result<()>,
) -> Result<()> {
    trace_with_clock(project, name, max_steps, simulate_platform, 0, emit)
}

/// Each host poll advances the explicit synthetic clock by tick_ms.
pub fn trace_with_clock(
    project: &Project,
    name: &str,
    max_steps: usize,
    simulate_platform: bool,
    tick_ms: u32,
    emit: impl FnMut(&Event) -> Result<()>,
) -> Result<()> {
    trace_with_options(
        project,
        name,
        max_steps,
        TraceOptions {
            simulate_platform,
            tick_ms,
            ..Default::default()
        },
        emit,
    )
}

#[derive(Default)]
pub struct TraceOptions {
    pub simulate_platform: bool,
    pub tick_ms: u32,
    pub input: Vec<replay::InputFrame>,
    /// Reload future input frames from this file during binary replay.
    pub input_reload: Option<std::path::PathBuf>,
    /// Receive the last presented frame when binary replay stops.
    pub final_frame: Option<Box<dyn FnOnce(resources::Surface) -> Result<()>>>,
    /// Emit SHA-256 `Event::SurfaceDigest` after each `DrawImages` call.
    pub surface_digests: bool,
}

pub fn trace_with_options(
    project: &Project,
    name: &str,
    max_steps: usize,
    options: TraceOptions,
    mut emit: impl FnMut(&Event) -> Result<()>,
) -> Result<()> {
    let TraceOptions {
        simulate_platform,
        tick_ms,
        input,
        input_reload,
        final_frame,
        surface_digests,
    } = options;
    anyhow::ensure!(
        input.is_empty() || (simulate_platform && tick_ms > 0),
        "input replay requires a simulated advancing clock"
    );
    anyhow::ensure!(
        simulate_platform || tick_ms == 0,
        "trace clock requires a simulated platform"
    );
    anyhow::ensure!(
        input_reload.is_none() || (simulate_platform && tick_ms > 0),
        "input reload requires a simulated advancing clock"
    );
    if name.to_ascii_lowercase().ends_with(".scn") {
        let mut session = session::Session::new(project, name)?;
        session.set_emit_surface_digests(surface_digests);
        let mut platform = TracePlatform {
            replay: replay::Replay::new(input)?,
            tick_ms,
            enabled: simulate_platform,
            joystick_enabled: input::InputSettings::from_values(&project.config.values)?
                .joystick_enabled,
            ..Default::default()
        };
        let mut input_reload = input_reload.map(replay::InputReload::new).transpose()?;
        let mut reload_error = None;
        let result = (|| {
            for step in 0..max_steps {
                if step.is_multiple_of(100_000)
                    && let Some(source) = &mut input_reload
                {
                    match source.refresh(&mut platform.replay) {
                        Ok(true) => {
                            reload_error = None;
                            eprintln!("REPLAY input updated at {} ms", platform.clock_ms);
                        }
                        Ok(false) => {}
                        Err(error) => {
                            let error = format!("{error:#}");
                            if reload_error.as_ref() != Some(&error) {
                                eprintln!(
                                    "REPLAY input rejected at {} ms: {error}",
                                    platform.clock_ms
                                );
                                reload_error = Some(error);
                            }
                        }
                    }
                }
                if !session.step(project, &mut platform, &mut emit)? {
                    return Ok(());
                }
            }
            session.digests(&mut emit)?;
            bail!(
                "{}:{:#x}: trace step budget {max_steps} exhausted at simulated clock {} ms",
                session.location().scenario,
                session.location().offset,
                platform.clock_ms,
            );
        })();
        if let Some(capture) = final_frame {
            let captured = session
                .display()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("trace has no display surface"))
                .and_then(capture);
            if let Err(capture_error) = captured {
                return match result {
                    Err(error) => {
                        Err(error
                            .context(format!("final frame capture also failed: {capture_error}")))
                    }
                    Ok(()) => Err(capture_error),
                };
            }
        }
        return result;
    }
    anyhow::ensure!(
        final_frame.is_none() && input_reload.is_none(),
        "frame capture and input reload require binary SCN execution"
    );
    let script = TextScript::parse(name, &project.read(name)?)?;
    let mut vm = TextVm::new(script);
    for _ in 0..max_steps {
        let event = vm.step()?;
        emit(&event)?;
        match event {
            Event::End => return Ok(()),
            Event::Wait { remaining_ms } => vm.input(Input::Tick(remaining_ms))?,
            Event::AwaitInput => vm.input(Input::Advance)?,
            _ => {}
        }
    }
    let l = vm.location();
    bail!(
        "{}:{:#x}: trace step budget {max_steps} exhausted",
        l.scenario,
        l.offset
    )
}

struct TracePlatform {
    edits: edit::Edits,
    replay: replay::Replay,
    enabled: bool,
    joystick_enabled: bool,
    mixer: audio::Mixer,
    class_style: u32,
    clock_ms: u32,
    tick_ms: u32,
}
impl Default for TracePlatform {
    fn default() -> Self {
        Self {
            edits: Default::default(),
            replay: Default::default(),
            enabled: true,
            joystick_enabled: false,
            mixer: audio::Mixer::default(),
            class_style: 0xb,
            clock_ms: 0,
            tick_ms: 0,
        }
    }
}
impl Host for TracePlatform {
    fn window_text(&mut self, window: u32, capacity: u32) -> Result<Vec<u8>> {
        self.edits.text(window, capacity)
    }
    fn calendar(&mut self, time: bool) -> Result<[u32; 4]> {
        Ok(if time { [0; 4] } else { [2000, 1, 1, 6] })
    }
    fn take_window_messages(&mut self) -> Vec<[u32; 3]> {
        std::mem::take(&mut self.replay.window_messages)
    }
    fn available(&self) -> bool {
        self.enabled
    }
    fn simulated(&self) -> bool {
        true
    }
    fn mouse_mapping(&mut self, value: u32) {
        self.replay.mapping(value);
    }
    fn poll(&mut self) -> Result<()> {
        self.clock_ms = self.clock_ms.wrapping_add(self.tick_ms);
        self.mixer.advance_ms(self.tick_ms);
        self.replay.advance(self.clock_ms);
        Ok(())
    }
    fn point(&mut self, request: &PlatformRequest) -> Result<[i32; 2]> {
        match request {
            PlatformRequest::ReadJoystick => Ok(input::JoystickState::reply(self.replay.joystick)),
            PlatformRequest::MouseButtons => Ok(self.replay.mouse_buttons()),
            PlatformRequest::CursorPosition => Ok(self.replay.cursor),
            PlatformRequest::MapCursor { point } => {
                viewport::ViewportTransform::default().to_logical(*point)
            }
            _ => bail!("unsupported point request: {request:?}"),
        }
    }
    fn install_sound(&mut self, id: u32, sound: Arc<resources::Sound>) -> Result<()> {
        self.mixer.install_sound(id, sound)
    }
    fn sound_command(
        &mut self,
        id: u32,
        command: &shiinario_scenario::SoundCommand,
    ) -> Result<u32> {
        self.mixer.sound_command(id, command)
    }
    fn fade_stream(&mut self, handle: u32, interval: u32, step: i32, target: u32) -> Result<()> {
        self.mixer.fade(handle, interval, step, target)
    }
    fn pause_stream(&mut self, handle: u32, paused: bool) -> Result<()> {
        self.mixer.pause(handle, paused);
        Ok(())
    }
    fn stop_stream(&mut self, handle: u32) -> Result<()> {
        self.mixer.stop(handle);
        Ok(())
    }
    fn play_stream(
        &mut self,
        handle: u32,
        stream: Arc<resources::AudioStream>,
        flags: u32,
    ) -> Result<()> {
        self.mixer.play(handle, stream, flags)
    }
    fn respond(&mut self, request: &PlatformRequest) -> Result<u32> {
        if let Some(value) = self.edits.respond(request)? {
            return Ok(value);
        }
        match request {
            PlatformRequest::SetCursorPosition { position } => {
                self.replay.cursor = *position;
                Ok(1)
            }
            PlatformRequest::TextInput { clear } => Ok(if *clear {
                0
            } else {
                self.replay.merged_controls(self.joystick_enabled)
            }),
            PlatformRequest::ReadKeyState { key } => Ok(self.replay.keys.query(*key, true)),
            PlatformRequest::ReadControls => Ok(self.replay.controls()),
            PlatformRequest::ReadMergedControls => {
                Ok(self.replay.merged_controls(self.joystick_enabled))
            }
            PlatformRequest::ReadMouseButtons => Ok(self.replay.mouse_button_mask()),
            PlatformRequest::ReadScanKey { scan } => Ok(self.replay.scan_key(*scan)),
            PlatformRequest::GetAudioStreamStatus { handle } => {
                Ok(self.mixer.stream_status(*handle))
            }
            // The portable trace reports no x86 rendering acceleration.
            PlatformRequest::CpuFeatures => Ok(0),
            PlatformRequest::ReleaseGraphics
            | PlatformRequest::SetFullscreen { .. }
            | PlatformRequest::SetMinimizeButton { .. } => Ok(1),
            PlatformRequest::InitializeAudio { .. } | PlatformRequest::InitializeGraphics => Ok(1),
            PlatformRequest::ReleaseAudio => {
                self.mixer.release_sounds();
                Ok(1)
            }
            PlatformRequest::ReadIniInteger { default, .. } => Ok(*default),
            PlatformRequest::MessageBox { flags, .. } => dialog::default_reply(*flags),
            PlatformRequest::ClockMilliseconds => Ok(self.clock_ms),
            PlatformRequest::WaitTaskTimer { epoch, duration } => {
                let ready = self.clock_ms.wrapping_sub(*epoch) >= *duration;
                // Model the original Sleep(1) between unsuccessful checks. A
                // zero tick retains the explicitly frozen research clock.
                if !ready && self.tick_ms != 0 {
                    self.clock_ms = self.clock_ms.wrapping_add(1);
                    self.mixer.advance_ms(1);
                    self.replay.advance(self.clock_ms);
                }
                Ok(u32::from(ready))
            }
            PlatformRequest::InvalidateRect { .. } | PlatformRequest::UpdateWindow => Ok(1),
            PlatformRequest::PumpMessages => {
                self.poll()?;
                Ok(1)
            }
            PlatformRequest::DisableIme => Ok(0),
            // SM_SWAPBUTTON: replay uses primary/secondary button identities.
            PlatformRequest::SystemMetric { index: 0 } => Ok(1920),
            PlatformRequest::SystemMetric { index: 1 } => Ok(1080),
            PlatformRequest::SystemMetric { index: 23 } => Ok(0),
            PlatformRequest::DeviceCaps {
                device: 0,
                index: 12,
            } => Ok(32),
            PlatformRequest::GetClassLong {
                window: 0,
                index: -26,
            } => Ok(self.class_style),
            PlatformRequest::SetClassLong {
                window: 0,
                index: -26,
                value,
            } => {
                let old = self.class_style;
                self.class_style = *value;
                Ok(old)
            }
            PlatformRequest::FindWindow { .. } => Ok(0),
            // No menu exists for the null handle. DestroyMenu returns FALSE.
            PlatformRequest::DestroyMenu { menu } => Ok(u32::from(*menu != 0)),
            PlatformRequest::SetWindowTitle { window: 0, .. } => Ok(1),
            _ => bail!("unsupported simulated platform request: {request:?}"),
        }
    }
}
pub fn open(path: impl AsRef<Path>) -> Result<Project> {
    Project::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trace_cursor_warp_is_visible_to_the_next_position_query() {
        let mut host = TracePlatform::default();
        assert_eq!(
            host.respond(&PlatformRequest::SetCursorPosition {
                position: [-12, 160]
            })
            .unwrap(),
            1
        );
        host.poll().unwrap();
        assert_eq!(
            host.point(&PlatformRequest::CursorPosition).unwrap(),
            [-12, 160]
        );
    }

    #[test]
    fn mouse_button_query_retains_middle_button_and_applies_mapping_once() {
        for buttons in 0..8u8 {
            for mapping in [0u32, 1, u32::MAX] {
                let mut host = TracePlatform {
                    replay: replay::Replay::new(vec![replay::InputFrame {
                        at_ms: 0,
                        cursor: Some([0; 2]),
                        mouse_buttons: buttons,
                        control_mask: 0,
                        keys: vec![],
                        scan_keys: vec![],
                        joystick: None,
                    }])
                    .unwrap(),
                    ..Default::default()
                };
                host.replay.advance(0);
                host.mouse_mapping(mapping);
                let expected =
                    shiinario_scenario::MouseButtonMapping { value: mapping }.map_buttons(buttons);
                assert_eq!(
                    host.respond(&PlatformRequest::ReadMouseButtons).unwrap(),
                    u32::from(expected)
                );
            }
        }
    }
    #[test]
    fn system_mouse_metric_does_not_reapply_the_script_button_mapping() {
        let mut host = TracePlatform::default();
        for mapping in [0, 1] {
            host.mouse_mapping(mapping);
            assert_eq!(
                host.respond(&PlatformRequest::SystemMetric { index: 23 })
                    .unwrap(),
                0
            );
        }
        assert!(
            host.respond(&PlatformRequest::SystemMetric { index: -1 })
                .is_err()
        );
    }
    #[test]
    fn timer_wait_checks_advance_one_millisecond_without_polling() {
        let mut clock = TracePlatform {
            clock_ms: u32::MAX - 1,
            tick_ms: 16,
            ..Default::default()
        };
        let request = PlatformRequest::WaitTaskTimer {
            epoch: u32::MAX - 1,
            duration: 3,
        };
        for now in [u32::MAX, 0, 1] {
            assert_eq!(clock.respond(&request).unwrap(), 0);
            assert_eq!(clock.clock_ms, now);
        }
        assert_eq!(clock.respond(&request).unwrap(), 1);
        assert_eq!(clock.clock_ms, 1);
        let mut frozen = TracePlatform::default();
        assert_eq!(
            frozen
                .respond(&PlatformRequest::WaitTaskTimer {
                    epoch: 0,
                    duration: 1
                })
                .unwrap(),
            0
        );
        assert_eq!(frozen.clock_ms, 0);
    }
    #[test]
    fn simulated_clock_advances_only_at_polls_and_wraps() {
        let mut clock = TracePlatform {
            clock_ms: u32::MAX - 7,
            tick_ms: 16,
            ..Default::default()
        };
        for _ in 0..2 {
            assert_eq!(
                clock.respond(&PlatformRequest::ClockMilliseconds).unwrap(),
                u32::MAX - 7
            );
        }
        clock.poll().unwrap();
        assert_eq!(
            clock.respond(&PlatformRequest::ClockMilliseconds).unwrap(),
            8
        );
        clock.respond(&PlatformRequest::PumpMessages).unwrap();
        assert_eq!(
            clock.respond(&PlatformRequest::ClockMilliseconds).unwrap(),
            24
        );
        let mut frozen = TracePlatform::default();
        frozen.poll().unwrap();
        frozen.respond(&PlatformRequest::PumpMessages).unwrap();
        assert_eq!(
            frozen.respond(&PlatformRequest::ClockMilliseconds).unwrap(),
            0
        );
    }
}
