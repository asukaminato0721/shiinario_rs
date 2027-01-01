//! Standalone MPEG Audio (MP1/MP2/MP3) stream decoder backed by symphonia.
use crate::audio::AudioInfo;
use anyhow::{Context, Result, anyhow, ensure};
use std::io::Cursor;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

const MAX_SAMPLES: u64 = 256 * 1024 * 1024;

/// Check whether `data` starts with an ID3v2 tag or a valid MPEG audio frame sync.
pub(crate) fn is_mpeg_audio(data: &[u8]) -> bool {
    let start = skip_id3v2(data).unwrap_or(0);
    data.get(start..start + 4)
        .is_some_and(is_valid_frame_header)
}

fn skip_id3v2(data: &[u8]) -> Option<usize> {
    if data.len() < 10 || &data[..3] != b"ID3" {
        return None;
    }
    let size_bytes = &data[6..10];
    if size_bytes.iter().any(|&b| b & 0x80 != 0) {
        return None;
    }
    let size = (usize::from(size_bytes[0]) << 21)
        | (usize::from(size_bytes[1]) << 14)
        | (usize::from(size_bytes[2]) << 7)
        | usize::from(size_bytes[3]);
    let footer = if data[5] & 0x10 != 0 { 10 } else { 0 };
    let end = 10usize.checked_add(size)?.checked_add(footer)?;
    (end <= data.len()).then_some(end)
}

fn is_valid_frame_header(header: &[u8]) -> bool {
    if header.len() < 4 {
        return false;
    }
    let sync = header[0] == 0xff && (header[1] & 0xe0) == 0xe0;
    let version = (header[1] >> 3) & 3;
    let layer = (header[1] >> 1) & 3;
    let bitrate = (header[2] >> 4) & 0x0f;
    let sample_rate = (header[2] >> 2) & 3;
    sync && version != 1 && layer != 0 && bitrate != 0 && bitrate != 0x0f && sample_rate != 3
}

pub(crate) fn decode(
    data: &[u8],
    mut output: impl FnMut(&[i16]) -> Result<()>,
) -> Result<AudioInfo> {
    let owned = data.to_vec();
    let mss = MediaSourceStream::new(Box::new(Cursor::new(owned)), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("mp3");
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| anyhow!("probing MPEG audio stream: {e}"))?;
    let track = format
        .default_track(TrackType::Audio)
        .context("MPEG audio stream contains no audio track")?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .context("MPEG audio track missing audio codec parameters")?
        .clone();
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!("initializing MPEG audio decoder: {e}"))?;

    let mut channels = 0u8;
    let mut sample_rate = 0u32;
    let mut emitted = 0u64;
    let mut float_buf = Vec::<f32>::new();
    let mut interleaved = Vec::<i16>::new();
    let mut finished = false;

    while !finished {
        match format.next_packet() {
            Ok(Some(packet)) => {
                if packet.track_id == track_id {
                    match decoder.decode(&packet) {
                        Ok(decoded) => {
                            let spec = decoded.spec();
                            let pkt_channels = u8::try_from(spec.channels().count())
                                .context("unsupported MPEG channel count")?;
                            let pkt_rate = spec.rate();
                            ensure!(
                                pkt_channels > 0
                                    && pkt_channels <= 8
                                    && pkt_rate > 0
                                    && pkt_rate <= 384_000,
                                "invalid MPEG audio parameters"
                            );
                            if channels == 0 {
                                channels = pkt_channels;
                                sample_rate = pkt_rate;
                            } else {
                                ensure!(
                                    channels == pkt_channels && sample_rate == pkt_rate,
                                    "MPEG audio parameters changed mid-stream"
                                );
                            }
                            float_buf.clear();
                            decoded.copy_to_vec_interleaved(&mut float_buf);
                            interleaved.clear();
                            interleaved.extend(
                                float_buf
                                    .iter()
                                    .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16),
                            );
                            emitted = emitted.saturating_add(interleaved.len() as u64);
                            ensure!(emitted <= MAX_SAMPLES, "MPEG audio sample limit exceeded");
                            if !interleaved.is_empty() {
                                output(&interleaved)?;
                            }
                        }
                        Err(symphonia::core::errors::Error::DecodeError(_)) => {}
                        Err(error) => return Err(anyhow!("decoding MPEG audio packet: {error}")),
                    }
                }
            }
            Ok(None) => {
                finished = true;
            }
            Err(symphonia::core::errors::Error::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                finished = true;
            }
            Err(error) => return Err(anyhow!("reading MPEG audio packet: {error}")),
        }
    }

    ensure!(channels > 0 && sample_rate > 0, "empty MPEG audio stream");
    Ok(AudioInfo {
        channels,
        sample_rate,
        samples_per_channel: emitted / u64::from(channels),
    })
}
