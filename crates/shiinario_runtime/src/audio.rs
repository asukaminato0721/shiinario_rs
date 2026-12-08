//! Stream playback, independent of SCN and windowing. Device output uses CPAL.
use crate::{
    buffer_audio::BufferVoice,
    resources::{AudioStream, Sound, StreamVolume},
};
#[cfg(not(target_arch = "wasm32"))]
use anyhow::{Context, bail};
use anyhow::{Result, ensure};
#[cfg(not(target_arch = "wasm32"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use shiinario_scenario::SoundCommand;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::{collections::BTreeMap, sync::Arc};

struct Voice {
    paused: bool,
    stream: Arc<AudioStream>,
    frame: u64,
    fraction: u64,
    looping: bool,
    volume: u32,
    gain: f32,
    fade: Option<Fade>,
}
struct Fade {
    period_ms: u64,
    elapsed: u64,
    step: i32,
    target: u32,
    stop: bool,
}
impl Voice {
    fn total_frames(&self) -> Option<u64> {
        let count = self.stream.sound.samples.len() as u64 / u64::from(self.stream.sound.channels);
        if !self.looping {
            return Some(count);
        }
        let range = self.stream.loop_range?;
        (range.repeats != 0)
            .then(|| count + u64::from(range.repeats - 1) * (range.end - range.start))
    }
    /// Advance on the output clock, independently of SCN scheduling. Returns
    /// true when the fade has stopped this voice.
    fn advance_fade(&mut self, frames: u64, rate: u32) -> bool {
        let Some(fade) = &mut self.fade else {
            return false;
        };
        fade.elapsed += frames * 1000;
        let period = fade.period_ms * u64::from(rate);
        while fade.elapsed >= period {
            fade.elapsed -= period;
            let next = (self.stream.volume.percent() as i32).wrapping_add(fade.step);
            let done = if fade.step > 0 {
                next >= fade.target as i32
            } else {
                next <= fade.target as i32
            };
            if done {
                let stop = fade.step < 0 && fade.stop;
                self.stream
                    .volume
                    .set_fade_percent(if stop { next as u32 } else { fade.target });
                self.fade = None;
                return stop;
            }
            self.stream.volume.set_fade_percent(next as u32);
        }
        false
    }
    fn frame_at(&self, frame: u64) -> Option<[f32; 2]> {
        let sound = &self.stream.sound;
        let channels = usize::from(sound.channels);
        let count = sound.samples.len() / channels;
        if count == 0 {
            return None;
        }
        let index = if self.looping
            && let Some(range) = self.stream.loop_range
        {
            let cycle = range.end - range.start;
            if let Some(total) = self.total_frames()
                && frame >= total
            {
                return None;
            }
            if frame < range.end {
                frame as usize
            } else if range.repeats != 0
                && frame >= range.end + u64::from(range.repeats - 1) * cycle
            {
                (frame - u64::from(range.repeats - 1) * cycle) as usize
            } else {
                (range.start + (frame - range.end) % cycle) as usize
            }
        } else if frame < count as u64 {
            frame as usize
        } else if self.looping {
            // Original 454790 leaves the decoded-byte counter at EOF. After
            // seeking to zero, it emits the first block and seeks again. Keep
            // that extra prefix: removing it changes the original loop audio.
            let prefix = self.stream.first_block_frames;
            let index = ((frame - count as u64) % (count + prefix) as u64) as usize;
            if index < prefix {
                index
            } else {
                index - prefix
            }
        } else {
            return None;
        };
        let left = f32::from(sound.samples[index * channels]) / 32768.0;
        let right = if channels == 2 {
            f32::from(sound.samples[index * channels + 1]) / 32768.0
        } else {
            left
        };
        Some([left, right])
    }
    fn next(&mut self, rate: u32) -> Option<[f32; 2]> {
        if self.paused {
            return Some([0.0; 2]);
        }
        let a = self.frame_at(self.frame)?;
        let b = self.frame_at(self.frame + 1).unwrap_or(a);
        let fraction = self.fraction as f32 / rate as f32;
        let volume = self.stream.volume.output_percent();
        if volume != self.volume {
            self.volume = volume;
            // DirectSound attenuation is in hundredths of a decibel.
            self.gain = if volume == 0 {
                0.0
            } else {
                10.0f32.powf(
                    StreamVolume::attenuation(volume).expect("validated stream volume") as f32
                        / 2000.0,
                )
            };
        }
        let sample = [
            (a[0] + (b[0] - a[0]) * fraction) * self.gain,
            (a[1] + (b[1] - a[1]) * fraction) * self.gain,
        ];
        self.fraction += u64::from(self.stream.sound.sample_rate);
        self.frame += self.fraction / u64::from(rate);
        self.fraction %= u64::from(rate);
        Some(sample)
    }
}

/// Deterministic mixer. Headless hosts advance it only by requesting frames.
#[derive(Default)]
pub struct Mixer {
    voices: BTreeMap<u32, Voice>,
    buffers: BTreeMap<u32, BufferVoice>,
}
impl Mixer {
    /// Precondition: the caller has exclusive access to the mixer.
    /// Postcondition: static buffers are absent. Stream voices retain their state.
    pub fn release_sounds(&mut self) {
        self.buffers.clear();
    }

    pub fn install_sound(&mut self, id: u32, sound: Arc<Sound>) -> Result<()> {
        ensure!(
            id < 256
                && matches!(sound.channels, 1 | 2)
                && sound.sample_rate > 0
                && sound
                    .samples
                    .len()
                    .is_multiple_of(usize::from(sound.channels)),
            "invalid sound buffer"
        );
        self.buffers.insert(id, BufferVoice::new(sound));
        Ok(())
    }
    pub fn sound_command(&mut self, id: u32, command: &SoundCommand) -> Result<u32> {
        ensure!(id < 256, "sound slot out of bounds");
        if matches!(command, SoundCommand::Release) {
            self.buffers.remove(&id);
            return Ok(1);
        }
        match self.buffers.get_mut(&id) {
            Some(buffer) => buffer.command(command),
            None => Ok(if matches!(command, SoundCommand::Status) {
                u32::MAX
            } else {
                1
            }),
        }
    }
    /// Advance a synthetic host using a fixed 48 kHz output clock.
    /// Do not mix this with rendering at a different output rate.
    pub fn advance_ms(&mut self, ms: u32) {
        let frames = u64::from(ms) * 48;
        for buffer in self.buffers.values_mut() {
            buffer.advance(frames, 48000);
        }
        self.voices.retain(|_, voice| {
            if voice.paused {
                return true;
            }
            if voice.frame_at(voice.frame).is_none() {
                return false;
            }
            let frames = if let Some(count) = voice.total_frames() {
                let remaining = ((count - voice.frame) * 48000 - voice.fraction)
                    .div_ceil(u64::from(voice.stream.sound.sample_rate));
                frames.min(remaining)
            } else {
                frames
            };
            if voice.advance_fade(frames, 48000) {
                return false;
            }
            let total = u128::from(voice.fraction)
                + u128::from(frames) * u128::from(voice.stream.sound.sample_rate);
            voice.frame =
                (u128::from(voice.frame) + total / 48000).min(u128::from(u64::MAX)) as u64;
            voice.fraction = (total % 48000) as u64;
            voice.frame_at(voice.frame).is_some()
        });
    }
    /// Original 2.36/2.47 workers sleep 5 ms and compare the counter before
    /// incrementing it: interval 30 means one volume step every 35 ms.
    pub fn fade(&mut self, handle: u32, interval: u32, step: i32, target: u32) -> Result<()> {
        // The native worker accepts the full 31-bit target; bit 31 controls
        // whether a descending fade stops playback. Values above 100 remain
        // observable through the stream-volume query.
        if let Some(voice) = self.voices.get_mut(&handle) {
            // Replacing a fade cancels the old worker even at the endpoint.
            voice.fade = None;
            if voice.frame_at(voice.frame).is_some()
                && voice.stream.volume.percent() != target & 0x7fffffff
            {
                voice.fade = Some(Fade {
                    period_ms: (u64::from(interval / 5).max(1) + 1) * 5,
                    elapsed: 0,
                    step: if step == 0 { -1 } else { step },
                    target: target & 0x7fffffff,
                    stop: target & 0x80000000 == 0,
                });
            }
        }
        Ok(())
    }
    pub fn play(&mut self, handle: u32, stream: Arc<AudioStream>, flags: u32) -> Result<()> {
        ensure!(
            matches!(flags, 0 | 2),
            "unresolved audio playback flags {flags:#x}"
        );
        let sound = &stream.sound;
        ensure!(
            matches!(sound.channels, 1 | 2) && sound.sample_rate > 0,
            "invalid stream format"
        );
        ensure!(
            sound
                .samples
                .len()
                .is_multiple_of(usize::from(sound.channels)),
            "incomplete audio frame"
        );
        let frames = sound.samples.len() / usize::from(sound.channels);
        ensure!(
            stream.loop_start_frame == 0 && stream.first_block_frames <= frames,
            "unresolved stream loop range"
        );
        if let Some(range) = stream.loop_range {
            ensure!(
                range.start < range.end && range.end <= frames as u64,
                "invalid audio loop frame range"
            );
        }
        ensure!(
            frames == 0 || stream.first_block_frames > 0,
            "missing stream block size"
        );
        ensure!(
            self.voices.contains_key(&handle) || self.voices.len() < 256,
            "audio voice limit exceeded"
        );
        self.voices.insert(
            handle,
            Voice {
                paused: false,
                stream,
                frame: 0,
                fraction: 0,
                looping: flags & 2 != 0,
                volume: u32::MAX,
                gain: 1.0,
                fade: None,
            },
        );
        Ok(())
    }
    pub fn pause(&mut self, handle: u32, paused: bool) {
        if let Some(voice) = self.voices.get_mut(&handle) {
            voice.paused = paused;
        }
    }
    pub fn stop(&mut self, handle: u32) {
        self.voices.remove(&handle);
    }
    pub fn is_playing(&self, handle: u32) -> bool {
        self.voices
            .get(&handle)
            .is_some_and(|voice| !voice.paused && voice.frame_at(voice.frame).is_some())
    }
    /// Original 456020 returns playback bit 0, fade bit 1 and worker bit 4.
    pub fn stream_status(&self, handle: u32) -> u32 {
        self.voices
            .get(&handle)
            .filter(|voice| voice.frame_at(voice.frame).is_some())
            .map_or(0, |voice| {
                0x11 | if voice.fade.is_some() { 2 } else { 0 } | if voice.paused { 4 } else { 0 }
            })
    }
    fn next_frame(&mut self, rate: u32) -> [f32; 2] {
        let mut sum = [0.0; 2];
        self.voices.retain(|_, voice| {
            if voice.paused {
                return true;
            }
            if let Some(frame) = voice.next(rate) {
                sum[0] += frame[0];
                sum[1] += frame[1];
                !voice.advance_fade(1, rate)
            } else {
                false
            }
        });
        for buffer in self.buffers.values_mut() {
            if let Some(frame) = buffer.next(rate) {
                sum[0] += frame[0];
                sum[1] += frame[1];
            }
        }
        [sum[0].clamp(-1.0, 1.0), sum[1].clamp(-1.0, 1.0)]
    }
    pub fn render(&mut self, output: &mut [f32], rate: u32, channels: u16) -> Result<()> {
        ensure!(
            rate > 0 && matches!(channels, 1 | 2),
            "unsupported output format"
        );
        ensure!(
            output.len().is_multiple_of(usize::from(channels)),
            "incomplete output frame"
        );
        for frame in output.chunks_exact_mut(usize::from(channels)) {
            let sample = self.next_frame(rate);
            if channels == 1 {
                frame[0] = (sample[0] + sample[1]) * 0.5;
            } else {
                frame.copy_from_slice(&sample);
            }
        }
        Ok(())
    }
}

/// Owns the device stream; dropping it stops playback. Async errors remain
/// observable by the host instead of being printed and forgotten.
#[cfg(not(target_arch = "wasm32"))]
pub struct AudioOutput {
    _stream: cpal::Stream,
    mixer: Arc<Mutex<Mixer>>,
    error: Arc<Mutex<Option<String>>>,
    frames: Arc<AtomicU64>,
}
#[cfg(not(target_arch = "wasm32"))]
impl AudioOutput {
    pub fn stream_status(&self, handle: u32) -> Result<u32> {
        self.check()?;
        Ok(self
            .mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .stream_status(handle))
    }
    pub fn fade(&self, handle: u32, interval: u32, step: i32, target: u32) -> Result<()> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .fade(handle, interval, step, target)
    }
    pub fn install_sound(&self, id: u32, sound: Arc<Sound>) -> Result<()> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .install_sound(id, sound)
    }
    pub fn sound_command(&self, id: u32, command: &SoundCommand) -> Result<u32> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .sound_command(id, command)
    }
    /// Precondition: the audio mixer lock is available.
    /// Postcondition: no static sound buffer remains in the device mixer.
    pub fn release_sounds(&self) -> Result<()> {
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .release_sounds();
        Ok(())
    }
    pub fn open() -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("no audio output device")?;
        let config = device
            .default_output_config()
            .context("audio output configuration")?;
        ensure!(
            matches!(config.channels(), 1 | 2),
            "audio device requires mono or stereo output"
        );
        let mixer = Arc::new(Mutex::new(Mixer::default()));
        let error = Arc::new(Mutex::new(None));
        let frames = Arc::new(AtomicU64::new(0));
        let build = |format| -> Result<cpal::Stream> {
            match format {
                cpal::SampleFormat::F32 => build::<f32>(
                    &device,
                    config.config(),
                    mixer.clone(),
                    error.clone(),
                    frames.clone(),
                ),
                cpal::SampleFormat::I16 => build::<i16>(
                    &device,
                    config.config(),
                    mixer.clone(),
                    error.clone(),
                    frames.clone(),
                ),
                cpal::SampleFormat::U16 => build::<u16>(
                    &device,
                    config.config(),
                    mixer.clone(),
                    error.clone(),
                    frames.clone(),
                ),
                _ => bail!("unsupported audio device sample format {format}"),
            }
        };
        let stream = build(config.sample_format())?;
        stream.play().context("start audio output")?;
        Ok(Self {
            _stream: stream,
            mixer,
            error,
            frames,
        })
    }
    pub fn check(&self) -> Result<()> {
        let error = self
            .error
            .lock()
            .map_err(|_| anyhow::anyhow!("audio error lock poisoned"))?;
        if let Some(error) = error.as_ref() {
            bail!("audio output: {error}");
        }
        Ok(())
    }
    pub fn pause(&self, handle: u32, paused: bool) -> Result<()> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .pause(handle, paused);
        Ok(())
    }
    pub fn stop(&self, handle: u32) -> Result<()> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .stop(handle);
        Ok(())
    }
    pub fn play(&self, handle: u32, stream: Arc<AudioStream>, flags: u32) -> Result<()> {
        self.check()?;
        self.mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .play(handle, stream, flags)
    }
    pub fn rendered_frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }
    pub fn is_playing(&self, handle: u32) -> Result<bool> {
        self.check()?;
        Ok(self
            .mixer
            .lock()
            .map_err(|_| anyhow::anyhow!("audio mixer lock poisoned"))?
            .is_playing(handle))
    }
}
#[cfg(not(target_arch = "wasm32"))]
fn build<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mixer: Arc<Mutex<Mixer>>,
    error: Arc<Mutex<Option<String>>>,
    frames: Arc<AtomicU64>,
) -> Result<cpal::Stream> {
    let channels = usize::from(config.channels);
    let rate = config.sample_rate;
    let callback_error = error.clone();
    Ok(device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            let Ok(mut mixer) = mixer.lock() else {
                data.fill(T::from_sample(0.0));
                if let Ok(mut error) = callback_error.lock() {
                    *error = Some("mixer lock poisoned".into());
                }
                return;
            };
            for frame in data.chunks_exact_mut(channels) {
                let sample = mixer.next_frame(rate);
                if channels == 1 {
                    frame[0] = T::from_sample((sample[0] + sample[1]) * 0.5);
                } else {
                    frame[0] = T::from_sample(sample[0]);
                    frame[1] = T::from_sample(sample[1]);
                }
            }
            frames.fetch_add((data.len() / channels) as u64, Ordering::Relaxed);
        },
        move |failure| {
            if matches!(
                failure.kind(),
                cpal::ErrorKind::Xrun
                    | cpal::ErrorKind::DeviceChanged
                    | cpal::ErrorKind::RealtimeDenied
            ) {
                return;
            }
            if let Ok(mut error) = error.lock() {
                *error = Some(failure.to_string());
            }
        },
        None,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{Resources, Sound};
    #[test]
    fn pause_keeps_stream_position_and_fade_until_resume() {
        let stream = synthetic();
        let mut mixer = Mixer::default();
        mixer.play(1, stream.clone(), 2).unwrap();
        mixer.advance_ms(3);
        mixer.fade(1, 20, -10, 50).unwrap();
        let position = mixer.voices[&1].frame;
        let fraction = mixer.voices[&1].fraction;
        mixer.pause(1, true);
        assert_eq!(mixer.stream_status(1), 0x17);
        mixer.advance_ms(1000);
        let mut output = [1.0; 64];
        mixer.render(&mut output, 48000, 2).unwrap();
        assert!(output.iter().all(|v| *v == 0.0));
        assert_eq!(mixer.voices[&1].frame, position);
        assert_eq!(mixer.voices[&1].fraction, fraction);
        assert_eq!(stream.volume.percent(), 100);
        mixer.pause(1, false);
        assert_eq!(mixer.stream_status(1), 0x13);
        mixer.advance_ms(30);
        assert_ne!(mixer.voices[&1].frame, position);
        assert!(stream.volume.percent() < 100);
    }
    #[test]
    fn configured_loops_repeat_the_range_and_finite_loops_keep_the_final_tail() {
        use crate::resources::AudioLoopRange;
        for (repeats, expected) in [
            (0, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3]),
            (1, vec![0, 1, 2, 3, 4, 5, 6, 7]),
            (2, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]),
            (3, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]),
        ] {
            let stream = Arc::new(AudioStream {
                sound: Sound {
                    sample_rate: 1000,
                    channels: 1,
                    samples: (0..8).map(|i| i * 1024).collect(),
                },
                loop_start_frame: 0,
                first_block_frames: 1,
                loop_range: Some(AudioLoopRange {
                    start: 2,
                    end: 6,
                    repeats,
                }),
                volume: StreamVolume::default(),
            });
            let mut mixer = Mixer::default();
            mixer.play(1, stream.clone(), 2).unwrap();
            let mut output = vec![0.0; 16];
            mixer.render(&mut output, 1000, 1).unwrap();
            let mut expected_pcm: Vec<_> = expected.iter().map(|&i| i as f32 / 32.0).collect();
            expected_pcm.resize(16, 0.0);
            assert_eq!(output, expected_pcm);
            mixer.play(1, stream.clone(), 2).unwrap();
            mixer.advance_ms(if repeats == 0 {
                10000
            } else {
                expected.len() as u32
            });
            assert_eq!(mixer.is_playing(1), repeats == 0);
            mixer.play(1, stream, 0).unwrap();
            mixer.advance_ms(8);
            assert!(!mixer.is_playing(1));
        }
    }
    fn synthetic() -> Arc<AudioStream> {
        let ogg = include_bytes!("../../shiinario_assets/tests/fixtures/sine.ogg");
        let mut data = b"OGV\0".to_vec();
        data.extend(836u32.to_le_bytes());
        data.extend((ogg.len() as u32).to_le_bytes());
        data.extend(b"fmt ");
        data.extend(16u32.to_le_bytes());
        data.extend(1u16.to_le_bytes());
        data.extend(1u16.to_le_bytes());
        data.extend(8000u32.to_le_bytes());
        data.extend(16000u32.to_le_bytes());
        data.extend(2u16.to_le_bytes());
        data.extend(16u16.to_le_bytes());
        data.extend(b"data");
        data.extend(800u32.to_le_bytes());
        data.extend(ogg);
        data.extend([0; 8]);
        let mut resources = Resources::default();
        let handle = resources.create_audio_stream(&data, 0x21).unwrap();
        resources.audio_stream(handle).unwrap().clone()
    }
    #[test]
    fn stream_status_tracks_playback_fades_stop_and_natural_completion() {
        let stream = synthetic();
        let mut mixer = Mixer::default();
        assert_eq!(mixer.stream_status(0), 0);
        assert_eq!(mixer.stream_status(1), 0);
        mixer.play(1, stream.clone(), 2).unwrap();
        assert_eq!(mixer.stream_status(1), 0x11);
        mixer.fade(1, 0, -100, 0x8000_0000).unwrap();
        assert_eq!(mixer.stream_status(1), 0x13);
        mixer.advance_ms(10);
        assert_eq!(mixer.stream_status(1), 0x11);
        stream.volume.set_percent(100).unwrap();
        mixer.fade(1, 0, -100, 0).unwrap();
        assert_eq!(mixer.stream_status(1), 0x13);
        mixer.advance_ms(10);
        assert_eq!(mixer.stream_status(1), 0);
        mixer.play(1, stream.clone(), 0).unwrap();
        mixer.advance_ms(100);
        assert_eq!(mixer.stream_status(1), 0);
        mixer.play(1, stream, 2).unwrap();
        mixer.stop(1);
        assert_eq!(mixer.stream_status(1), 0);
    }
    #[test]
    fn releasing_a_sound_stops_playback_and_drops_the_mixer_reference() {
        let sound = Arc::new(Sound {
            channels: 1,
            sample_rate: 48000,
            samples: vec![1234; 16],
        });
        let mut mixer = Mixer::default();
        mixer.install_sound(2, sound.clone()).unwrap();
        assert_eq!(Arc::strong_count(&sound), 2);
        mixer
            .sound_command(2, &SoundCommand::Play { flags: 1 })
            .unwrap();
        assert_eq!(mixer.sound_command(2, &SoundCommand::Status).unwrap(), 5);
        mixer.sound_command(2, &SoundCommand::Release).unwrap();
        assert_eq!(Arc::strong_count(&sound), 1);
        assert_eq!(
            mixer.sound_command(2, &SoundCommand::Status).unwrap(),
            u32::MAX
        );
        mixer.sound_command(2, &SoundCommand::Release).unwrap();
        let mut output = [1.0; 8];
        mixer.render(&mut output, 48000, 1).unwrap();
        assert_eq!(output, [0.0; 8]);
    }
    #[test]
    fn releasing_all_sounds_preserves_streams_and_allows_new_buffers() {
        let sound = Arc::new(Sound {
            channels: 1,
            sample_rate: 48000,
            samples: vec![1234; 16],
        });
        let stream = synthetic();
        let mut mixer = Mixer::default();
        mixer.play(1, stream, 2).unwrap();
        for id in [0, 127, 255] {
            mixer.install_sound(id, sound.clone()).unwrap();
            mixer
                .sound_command(id, &SoundCommand::Play { flags: 1 })
                .unwrap();
        }
        assert_eq!(Arc::strong_count(&sound), 4);
        mixer.release_sounds();
        mixer.release_sounds();
        assert_eq!(Arc::strong_count(&sound), 1);
        assert_eq!(mixer.stream_status(1), 0x11);
        for id in [0, 127, 255] {
            assert_eq!(
                mixer.sound_command(id, &SoundCommand::Status).unwrap(),
                u32::MAX
            );
        }
        mixer.stop(1);
        let mut output = [1.0; 8];
        mixer.render(&mut output, 48000, 1).unwrap();
        assert_eq!(output, [0.0; 8]);
        mixer.install_sound(255, sound).unwrap();
        mixer
            .sound_command(255, &SoundCommand::Play { flags: 1 })
            .unwrap();
        mixer.render(&mut output, 48000, 1).unwrap();
        assert!(output.iter().all(|&sample| sample > 0.0));
    }
    #[test]
    fn static_buffers_restart_loop_stop_replace_and_mix_with_streams() {
        let sound = Arc::new(Sound {
            sample_rate: 1000,
            channels: 1,
            samples: vec![8192, 16384, -8192],
        });
        let mut mixer = Mixer::default();
        assert_eq!(
            mixer.sound_command(23, &SoundCommand::Status).unwrap(),
            u32::MAX
        );
        assert_eq!(
            mixer
                .sound_command(23, &SoundCommand::Play { flags: 1 })
                .unwrap(),
            1
        );
        mixer.install_sound(23, sound.clone()).unwrap();
        assert_eq!(mixer.sound_command(23, &SoundCommand::Status).unwrap(), 0);
        mixer
            .sound_command(23, &SoundCommand::Play { flags: 0 })
            .unwrap();
        let mut pcm = [0.0; 4];
        mixer.render(&mut pcm, 1000, 1).unwrap();
        assert_eq!(pcm, [0.25, 0.5, -0.25, 0.0]);
        assert_eq!(mixer.sound_command(23, &SoundCommand::Status).unwrap(), 0);
        mixer
            .sound_command(23, &SoundCommand::Play { flags: 1 })
            .unwrap();
        mixer.render(&mut pcm, 1000, 1).unwrap();
        assert_eq!(pcm, [0.25, 0.5, -0.25, 0.25]); // no OGV repeated-prefix quirk
        assert_eq!(mixer.sound_command(23, &SoundCommand::Status).unwrap(), 5);
        mixer
            .sound_command(23, &SoundCommand::Play { flags: 0 })
            .unwrap();
        mixer.render(&mut pcm[..1], 1000, 1).unwrap();
        assert_eq!(pcm[0], 0.25);
        mixer.sound_command(23, &SoundCommand::Stop).unwrap();
        assert_eq!(mixer.sound_command(23, &SoundCommand::Status).unwrap(), 0);
        mixer
            .sound_command(23, &SoundCommand::Play { flags: 1 })
            .unwrap();
        mixer.install_sound(23, sound).unwrap();
        mixer.render(&mut pcm, 1000, 1).unwrap();
        assert_eq!(pcm, [0.0; 4]);
        let stream = Arc::new(AudioStream {
            sound: Sound {
                sample_rate: 1000,
                channels: 1,
                samples: vec![8192; 4],
            },
            loop_start_frame: 0,
            first_block_frames: 1,
            loop_range: None,
            volume: StreamVolume::default(),
        });
        mixer.play(23, stream, 0).unwrap(); // same numeric handle uses separate channel
        mixer
            .sound_command(23, &SoundCommand::Play { flags: 0 })
            .unwrap();
        mixer.render(&mut pcm, 1000, 1).unwrap();
        assert_eq!(pcm, [0.5, 0.75, 0.0, 0.25]);
    }

    #[test]
    fn static_buffer_controls_and_headless_clock() {
        let sound = Arc::new(Sound {
            sample_rate: 22050,
            channels: 2,
            samples: vec![16384; 882],
        });
        let make = || {
            let mut mixer = Mixer::default();
            mixer.install_sound(1, sound.clone()).unwrap();
            mixer
                .sound_command(1, &SoundCommand::Play { flags: 1 })
                .unwrap();
            mixer
        };
        let mut mixer = make();
        mixer
            .sound_command(1, &SoundCommand::Volume { attenuation: -2000 })
            .unwrap();
        mixer
            .sound_command(1, &SoundCommand::Pan { attenuation: 2000 })
            .unwrap();
        let mut pcm = [0.0; 2];
        mixer.render(&mut pcm, 48000, 2).unwrap();
        assert!((pcm[0] - 0.005).abs() < 1e-6 && (pcm[1] - 0.05).abs() < 1e-6);
        mixer
            .sound_command(
                1,
                &SoundCommand::Pan {
                    attenuation: -10000,
                },
            )
            .unwrap();
        mixer.render(&mut pcm, 48000, 2).unwrap();
        assert!((pcm[0] - 0.05).abs() < 1e-6 && pcm[1] == 0.0);
        mixer
            .sound_command(
                1,
                &SoundCommand::Volume {
                    attenuation: -10000,
                },
            )
            .unwrap();
        mixer.render(&mut pcm, 48000, 2).unwrap();
        assert_eq!(pcm, [0.0; 2]);
        for hz in [100, 44100, 200000, 0] {
            let mut fast = make();
            let mut rendered = make();
            let varying = Arc::new(Sound {
                sample_rate: 22050,
                channels: 1,
                samples: (0..441).map(|i| (i * 73 - 16000) as i16).collect(),
            });
            for m in [&mut fast, &mut rendered] {
                m.install_sound(1, varying.clone()).unwrap();
                m.sound_command(1, &SoundCommand::Play { flags: 1 })
                    .unwrap();
                m.sound_command(1, &SoundCommand::Frequency { hz }).unwrap();
            }
            fast.advance_ms(37);
            rendered
                .render(&mut vec![0.0; 37 * 48 * 2], 48000, 2)
                .unwrap();
            let mut a = [0.0; 40];
            let mut b = a;
            fast.render(&mut a, 48000, 2).unwrap();
            rendered.render(&mut b, 48000, 2).unwrap();
            assert_eq!(a, b);
        }
        mixer
            .sound_command(1, &SoundCommand::Play { flags: 0 })
            .unwrap();
        mixer
            .sound_command(1, &SoundCommand::Frequency { hz: 44100 })
            .unwrap();
        mixer.advance_ms(9);
        assert_eq!(mixer.sound_command(1, &SoundCommand::Status).unwrap(), 1);
        mixer.advance_ms(1);
        assert_eq!(mixer.sound_command(1, &SoundCommand::Status).unwrap(), 0);
        assert!(
            mixer
                .sound_command(1, &SoundCommand::Frequency { hz: 99 })
                .is_err()
        );
        assert!(
            mixer
                .sound_command(1, &SoundCommand::Pan { attenuation: 10001 })
                .is_err()
        );
        assert!(
            mixer
                .sound_command(1, &SoundCommand::Volume { attenuation: 1 })
                .is_err()
        );
        assert!(
            mixer
                .sound_command(1, &SoundCommand::Play { flags: 2 })
                .is_err()
        );
    }

    #[test]
    fn resampling_chunking_restart_failure_and_channel_mix() {
        let stream = Arc::new(AudioStream {
            sound: Sound {
                sample_rate: 2,
                channels: 2,
                samples: vec![8192, -8192, 16384, -16384, 8192, -8192],
            },
            loop_start_frame: 0,
            first_block_frames: 1,
            loop_range: None,
            volume: StreamVolume::default(),
        });
        let mut mixer = Mixer::default();
        mixer.play(1, stream.clone(), 0).unwrap();
        let mut first = [0.0; 8];
        mixer.render(&mut first, 4, 2).unwrap();
        assert_eq!(
            first,
            [0.25, -0.25, 0.375, -0.375, 0.5, -0.5, 0.375, -0.375]
        );
        // Rejected requests must not replace or rewind a playing voice.
        assert!(mixer.play(1, stream.clone(), 0x30002).is_err());
        let mut end = [0.0; 6];
        mixer.render(&mut end, 4, 2).unwrap();
        assert_eq!(end, [0.25, -0.25, 0.25, -0.25, 0.0, 0.0]);
        assert!(!mixer.is_playing(1));
        mixer.play(1, stream.clone(), 2).unwrap();
        let mut whole = [0.0; 62];
        mixer.render(&mut whole, 7, 2).unwrap();
        mixer.play(1, stream.clone(), 2).unwrap();
        let mut chunks = [0.0; 62];
        for chunk in chunks.chunks_mut(6) {
            mixer.render(chunk, 7, 2).unwrap();
        }
        assert_eq!(whole, chunks);
        mixer.play(2, stream, 2).unwrap();
        let mut mono = [1.0; 32];
        mixer.render(&mut mono, 2, 1).unwrap();
        assert_eq!(mono, [0.0; 32]);
        mixer.stop(1);
        mixer.stop(2);
        assert!(!mixer.is_playing(1));
        assert!(mixer.render(&mut mono, 0, 1).is_err());
        assert!(mixer.render(&mut mono[..3], 8000, 2).is_err());
    }
    #[test]
    #[ignore = "requires a live audio output device; plays a short synthetic sine"]
    fn native_audio_device_callback() {
        let output = AudioOutput::open().unwrap();
        output.play(1, synthetic(), 0).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while (output.rendered_frames() == 0 || output.is_playing(1).unwrap())
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
            output.check().unwrap();
        }
        assert!(
            output.rendered_frames() > 0,
            "audio device did not request frames"
        );
        assert!(
            !output.is_playing(1).unwrap(),
            "device did not consume the test voice"
        );
        std::thread::sleep(std::time::Duration::from_millis(150));
        output.check().unwrap();
    }
}
