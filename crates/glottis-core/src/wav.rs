//! Zero-dependency WAV audio encoder and decoder (mono/stereo 16-bit/24-bit PCM and 32-bit float).

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Decoded mono audio buffer in `[-1.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct WavAudio {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Mono floating-point samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

/// Reads a WAV file from disk and returns mono floating-point samples.
///
/// Supports uncompressed PCM (8-bit, 16-bit, 24-bit, 32-bit) and 32-bit IEEE float,
/// automatically downmixing multi-channel audio to mono.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be read or is not a supported WAV file.
pub fn read_wav<P: AsRef<Path>>(path: P) -> io::Result<WavAudio> {
    let bytes = fs::read(path)?;
    decode_wav(&bytes)
}

/// Decodes a WAV byte slice into mono floating-point samples.
///
/// # Errors
/// Returns an [`io::Error`] if the header is malformed or uses an unsupported format.
#[allow(clippy::too_many_lines)]
pub fn decode_wav(bytes: &[u8]) -> io::Result<WavAudio> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a valid RIFF/WAVE file",
        ));
    }

    let mut offset = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut num_channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while offset
        .checked_add(8)
        .is_some_and(|hdr_end| hdr_end <= bytes.len())
    {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;

        let Some(chunk_end) = offset.checked_add(chunk_size) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "WAV chunk size overflow",
            ));
        };
        if chunk_end > bytes.len() {
            if chunk_id == b"data" || chunk_id == b"fmt " {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated WAV chunk",
                ));
            }
            break;
        }
        let chunk = &bytes[offset..chunk_end];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            let fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            let ch = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sr = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bps = u16::from_le_bytes([chunk[14], chunk[15]]);
            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE) by inspecting the SubFormat GUID first two bytes.
            let resolved_fmt = if fmt == 0xFFFE && chunk.len() >= 26 {
                u16::from_le_bytes([chunk[24], chunk[25]])
            } else {
                fmt
            };
            audio_format = Some(resolved_fmt);
            num_channels = Some(ch);
            sample_rate = Some(sr);
            bits_per_sample = Some(bps);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }

        // Chunks are word-aligned (padded to even byte count).
        let Some(next_offset) = chunk_end.checked_add(chunk_size & 1) else {
            break;
        };
        offset = next_offset;
    }

    let fmt = audio_format
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing fmt chunk in WAV"))?;
    let channels = usize::from(num_channels.unwrap_or(0));
    let sr = sample_rate.unwrap_or(0);
    let bps = bits_per_sample.unwrap_or(0);
    let data = data_slice
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing data chunk in WAV"))?;

    if channels == 0 || !(1_000..=768_000).contains(&sr) || bps == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV format parameters",
        ));
    }

    if !matches!((fmt, bps), (1, 8 | 16 | 24 | 32) | (3, 32)) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported WAV format={fmt} bits={bps}"),
        ));
    }

    let bytes_per_sample = usize::from(bps / 8);
    let frame_bytes = bytes_per_sample * channels;
    if frame_bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV frame size",
        ));
    }

    let frame_count = data.len() / frame_bytes;
    let mut samples = Vec::with_capacity(frame_count);
    let inv_channels = 1.0 / (channels as f32);

    for frame in data.chunks_exact(frame_bytes) {
        let mut sum = 0.0_f32;
        for ch_bytes in frame.chunks_exact(bytes_per_sample) {
            let val = match (fmt, bps) {
                (1, 8) => (f32::from(ch_bytes[0]) - 128.0) / 128.0,
                (1, 16) => f32::from(i16::from_le_bytes([ch_bytes[0], ch_bytes[1]])) / 32_768.0,
                (1, 24) => {
                    let sign = if ch_bytes[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    let raw = i32::from_le_bytes([ch_bytes[0], ch_bytes[1], ch_bytes[2], sign]);
                    (raw as f32) / 8_388_608.0
                }
                (1, 32) => {
                    let raw =
                        i32::from_le_bytes([ch_bytes[0], ch_bytes[1], ch_bytes[2], ch_bytes[3]]);
                    (raw as f32) / 2_147_483_648.0
                }
                (3, 32) => {
                    let raw =
                        f32::from_le_bytes([ch_bytes[0], ch_bytes[1], ch_bytes[2], ch_bytes[3]]);
                    if raw.is_finite() {
                        raw.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                }
                _ => unreachable!("WAV format validated above"),
            };
            sum += val;
        }
        let mixed = sum * inv_channels;
        samples.push(if mixed.is_finite() {
            mixed.clamp(-1.0, 1.0)
        } else {
            0.0
        });
    }

    Ok(WavAudio {
        sample_rate: sr,
        samples,
    })
}

/// Writes mono floating-point samples in `[-1.0, 1.0]` as a standard 16-bit PCM WAV file.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be created or written.
pub fn write_wav_i16<P: AsRef<Path>>(path: P, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    encode_wav_i16(&mut writer, sample_rate, samples)?;
    writer.flush()
}

/// Writes stereo (`[left, right]`) floating-point sample pairs in `[-1.0, 1.0]` as a standard
/// interleaved 2-channel 16-bit PCM WAV file (for 3D binaural synthesis).
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be created or written.
pub fn write_wav_stereo_i16<P: AsRef<Path>>(
    path: P,
    sample_rate: u32,
    frames: &[[f32; 2]],
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    encode_wav_stereo_i16(&mut writer, sample_rate, frames)?;
    writer.flush()
}

/// Encodes stereo (`[left, right]`) floating-point frames as an interleaved 2-channel 16-bit PCM
/// WAV stream into any [`Write`] sink.
///
/// # Errors
/// Returns an [`io::Error`] if writing fails or the payload exceeds 4 GiB.
pub fn encode_wav_stereo_i16<W: Write>(
    writer: &mut W,
    sample_rate: u32,
    frames: &[[f32; 2]],
) -> io::Result<()> {
    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let data_bytes: u32 = frames
        .len()
        .checked_mul(4)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV size overflow"))?;

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?;
    writer.write_all(&num_channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;

    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;

    for &[left, right] in frames {
        for sample in [left, right] {
            let clamped = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let quantized = (clamped * f32::from(i16::MAX)).round() as i16;
            writer.write_all(&quantized.to_le_bytes())?;
        }
    }

    Ok(())
}

/// Encodes mono floating-point samples as a 16-bit PCM WAV stream into any [`Write`] sink.
///
/// # Errors
/// Returns an [`io::Error`] if writing fails.
pub fn encode_wav_i16<W: Write>(
    writer: &mut W,
    sample_rate: u32,
    samples: &[f32],
) -> io::Result<()> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let data_bytes: u32 = samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV size overflow"))?;

    // RIFF header
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    // fmt chunk
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?; // PCM chunk size
    writer.write_all(&1u16.to_le_bytes())?; // AudioFormat = 1 (PCM)
    writer.write_all(&num_channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;

    // data chunk
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;

    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let quantized = (clamped * f32::from(i16::MAX)).round() as i16;
        writer.write_all(&quantized.to_le_bytes())?;
    }

    Ok(())
}

/// Quantizes a normalized floating-point sample in `[-1.0, 1.0]` to a 24-bit signed
/// little-endian PCM triple in `[-8_388_607, 8_388_607]`.
#[inline]
fn quantize_i24_le(sample: f32) -> [u8; 3] {
    let clamped = if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let quantized =
        ((f64::from(clamped) * 8_388_607.0).round() as i32).clamp(-8_388_607, 8_388_607);
    let bytes = quantized.to_le_bytes();
    [bytes[0], bytes[1], bytes[2]]
}

/// Writes a standard 44-byte uncompressed PCM RIFF/WAVE header (`AudioFormat = 1`).
fn write_pcm_header<W: Write>(
    writer: &mut W,
    num_channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data_bytes: u32,
    pad_byte: u32,
) -> io::Result<()> {
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .and_then(|n| n.checked_add(pad_byte))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV size overflow"))?;

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?;
    writer.write_all(&num_channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;

    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

/// Encodes mono floating-point samples in `[-1.0, 1.0]` as a studio 24-bit signed
/// little-endian PCM WAV byte vector (`AudioFormat = 1`, `BitsPerSample = 24`).
#[must_use]
pub fn encode_wav_i24(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
    let max_samples = (u32::MAX as usize - 37) / 3;
    let clamped_samples = if samples.len() > max_samples {
        &samples[..max_samples]
    } else {
        samples
    };
    let data_bytes = (clamped_samples.len() * 3) as u32;
    let pad_byte = data_bytes & 1;
    let mut buf = Vec::with_capacity(44 + (data_bytes as usize) + (pad_byte as usize));
    let _ = write_pcm_header(&mut buf, 1, sample_rate, 24, data_bytes, pad_byte);
    for &sample in clamped_samples {
        buf.extend_from_slice(&quantize_i24_le(sample));
    }
    if pad_byte == 1 {
        buf.push(0);
    }
    buf
}

/// Writes mono floating-point samples in `[-1.0, 1.0]` as a studio 24-bit signed
/// little-endian PCM WAV file.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be created, writing fails, or the payload
/// exceeds the 4 GiB RIFF/WAV limit.
pub fn write_wav_i24<P: AsRef<Path>>(path: P, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let data_bytes: u32 = samples
        .len()
        .checked_mul(3)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
    let pad_byte = data_bytes & 1;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_pcm_header(&mut writer, 1, sample_rate, 24, data_bytes, pad_byte)?;
    for &sample in samples {
        writer.write_all(&quantize_i24_le(sample))?;
    }
    if pad_byte == 1 {
        writer.write_all(&[0u8])?;
    }
    writer.flush()
}

/// Encodes stereo (`[left, right]`) floating-point frames in `[-1.0, 1.0]` as a studio
/// interleaved 2-channel 24-bit signed little-endian PCM WAV byte vector.
#[must_use]
pub fn encode_wav_stereo_i24(sample_rate: u32, frames: &[[f32; 2]]) -> Vec<u8> {
    let max_frames = (u32::MAX as usize - 36) / 6;
    let clamped_frames = if frames.len() > max_frames {
        &frames[..max_frames]
    } else {
        frames
    };
    let data_bytes = (clamped_frames.len() * 6) as u32;
    let mut buf = Vec::with_capacity(44 + (data_bytes as usize));
    let _ = write_pcm_header(&mut buf, 2, sample_rate, 24, data_bytes, 0);
    for &[left, right] in clamped_frames {
        buf.extend_from_slice(&quantize_i24_le(left));
        buf.extend_from_slice(&quantize_i24_le(right));
    }
    buf
}

/// Writes stereo (`[left, right]`) floating-point frames in `[-1.0, 1.0]` as a studio
/// interleaved 2-channel 24-bit signed little-endian PCM WAV file.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be created, writing fails, or the payload
/// exceeds the 4 GiB RIFF/WAV limit.
pub fn write_wav_stereo_i24<P: AsRef<Path>>(
    path: P,
    sample_rate: u32,
    frames: &[[f32; 2]],
) -> io::Result<()> {
    let data_bytes: u32 = frames
        .len()
        .checked_mul(6)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_pcm_header(&mut writer, 2, sample_rate, 24, data_bytes, 0)?;
    for &[left, right] in frames {
        writer.write_all(&quantize_i24_le(left))?;
        writer.write_all(&quantize_i24_le(right))?;
    }
    writer.flush()
}

/// Writes mono floating-point samples in `[-1.0, 1.0]` as a 32-bit IEEE float WAV file.
///
/// # Errors
/// Returns an [`io::Error`] if the file cannot be created or written.
pub fn write_wav_f32<P: AsRef<Path>>(path: P, sample_rate: u32, samples: &[f32]) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    encode_wav_f32(&mut writer, sample_rate, samples)?;
    writer.flush()
}

/// Encodes mono floating-point samples as a 32-bit IEEE float WAV stream (`AudioFormat = 3`)
/// into any [`Write`] sink.
///
/// # Errors
/// Returns an [`io::Error`] if writing fails or the payload exceeds 4 GiB.
pub fn encode_wav_f32<W: Write>(
    writer: &mut W,
    sample_rate: u32,
    samples: &[f32],
) -> io::Result<()> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 32;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let data_bytes: u32 = samples
        .len()
        .checked_mul(4)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "WAV size overflow"))?;

    // RIFF header
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    // fmt chunk
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?; // standard fmt chunk size
    writer.write_all(&3u16.to_le_bytes())?; // AudioFormat = 3 (IEEE float)
    writer.write_all(&num_channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;

    // data chunk
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;

    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        writer.write_all(&clamped.to_le_bytes())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_wav_roundtrip() {
        let mut buf = Vec::new();
        let samples = [0.0_f32, 0.5, -0.5, 0.9];
        encode_wav_i16(&mut buf, 44_100, &samples).expect("encode wav");
        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(&buf[8..12], b"WAVE");
        assert_eq!(&buf[36..40], b"data");
        assert_eq!(buf.len(), 44 + samples.len() * 2);

        let decoded = decode_wav(&buf).expect("decode wav");
        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.samples.len(), samples.len());
        for (a, b) in samples.iter().zip(decoded.samples.iter()) {
            assert!((a - b).abs() < 1e-3, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn encodes_and_decodes_wav_f32_roundtrip() {
        let mut buf = Vec::new();
        let samples = [0.0_f32, 0.123_456, -0.789_012, 0.999_999, -1.0, 1.0];
        encode_wav_f32(&mut buf, 48_000, &samples).expect("encode wav f32");
        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(&buf[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([buf[20], buf[21]]), 3);
        assert_eq!(u16::from_le_bytes([buf[34], buf[35]]), 32);
        assert_eq!(&buf[36..40], b"data");
        assert_eq!(buf.len(), 44 + samples.len() * 4);

        let decoded = decode_wav(&buf).expect("decode wav f32");
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.samples.len(), samples.len());
        for (a, b) in samples.iter().zip(decoded.samples.iter()) {
            assert!((a - b).abs() < 1e-6, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn encodes_and_decodes_mono_wav_i24_roundtrip_96khz() {
        let samples = [
            0.0_f32,
            0.123_456_7,
            -0.789_012_3,
            0.5,
            -0.5,
            0.999_99,
            -0.999_99,
            1.0,
            -1.0,
            0.000_05,
        ];
        let buf = encode_wav_i24(96_000, &samples);
        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(&buf[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([buf[20], buf[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([buf[22], buf[23]]), 1); // Mono
        assert_eq!(
            u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            96_000
        );
        assert_eq!(
            u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            288_000
        );
        assert_eq!(u16::from_le_bytes([buf[32], buf[33]]), 3); // BlockAlign
        assert_eq!(u16::from_le_bytes([buf[34], buf[35]]), 24); // BitsPerSample
        assert_eq!(&buf[36..40], b"data");
        assert_eq!(buf.len(), 44 + samples.len() * 3);

        let decoded = decode_wav(&buf).expect("decode mono i24 wav");
        assert_eq!(decoded.sample_rate, 96_000);
        assert_eq!(decoded.samples.len(), samples.len());
        for (&orig, &dec) in samples.iter().zip(decoded.samples.iter()) {
            assert!(
                (orig - dec).abs() < 1e-5,
                "mono 24-bit round-trip error >= 1e-5: orig={orig}, dec={dec}"
            );
        }

        // Verify odd sample count includes RIFF word-alignment pad byte and decodes exact count.
        let odd_samples = [0.25_f32, -0.75, 0.333_333];
        let odd_buf = encode_wav_i24(96_000, &odd_samples);
        assert_eq!(odd_buf.len() & 1, 0);
        let decoded_odd = decode_wav(&odd_buf).expect("decode odd-length mono i24 wav");
        assert_eq!(decoded_odd.sample_rate, 96_000);
        assert_eq!(decoded_odd.samples.len(), odd_samples.len());
        for (&orig, &dec) in odd_samples.iter().zip(decoded_odd.samples.iter()) {
            assert!((orig - dec).abs() < 1e-5);
        }

        // Verify disk write/read round-trip via `write_wav_i24`.
        let tmp_path = std::env::temp_dir().join(format!(
            "glottis_test_mono_i24_96k_{}.wav",
            std::process::id()
        ));
        write_wav_i24(&tmp_path, 96_000, &samples).expect("write mono i24 wav");
        let on_disk = read_wav(&tmp_path).expect("read mono i24 wav");
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(on_disk.sample_rate, 96_000);
        assert_eq!(on_disk.samples.len(), samples.len());
        for (&orig, &dec) in samples.iter().zip(on_disk.samples.iter()) {
            assert!((orig - dec).abs() < 1e-5);
        }
    }

    #[test]
    fn encodes_and_decodes_stereo_wav_i24_roundtrip_96khz() {
        let frames: &[[f32; 2]] = &[
            [0.0, 0.0],
            [0.25, 0.75],
            [-0.812_345, 0.432_109],
            [1.0, -1.0],
            [-0.999_95, -0.500_05],
            [0.111_111, 0.222_222],
        ];
        let buf = encode_wav_stereo_i24(96_000, frames);
        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(&buf[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([buf[20], buf[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([buf[22], buf[23]]), 2); // Stereo
        assert_eq!(
            u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            96_000
        );
        assert_eq!(
            u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            576_000
        );
        assert_eq!(u16::from_le_bytes([buf[32], buf[33]]), 6); // BlockAlign
        assert_eq!(u16::from_le_bytes([buf[34], buf[35]]), 24); // BitsPerSample
        assert_eq!(&buf[36..40], b"data");
        assert_eq!(buf.len(), 44 + frames.len() * 6);

        // Verify per-channel 24-bit payloads directly.
        for (i, &[left, right]) in frames.iter().enumerate() {
            let base = 44 + i * 6;
            for (ch, expected) in [(0usize, left), (1usize, right)] {
                let b = &buf[base + ch * 3..base + ch * 3 + 3];
                let sign = if b[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                let raw = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                let recovered = (raw as f32) / 8_388_608.0;
                assert!(
                    (expected - recovered).abs() < 1e-5,
                    "stereo 24-bit channel {ch} frame {i} error >= 1e-5: expected={expected}, got={recovered}"
                );
            }
        }

        // Verify `decode_wav` downmix round-trip accuracy (< 1e-5) at 96 kHz.
        let decoded = decode_wav(&buf).expect("decode stereo i24 wav");
        assert_eq!(decoded.sample_rate, 96_000);
        assert_eq!(decoded.samples.len(), frames.len());
        for (&[left, right], &mono) in frames.iter().zip(decoded.samples.iter()) {
            let expected_mono = f32::midpoint(left, right);
            assert!(
                (expected_mono - mono).abs() < 1e-5,
                "stereo 24-bit decode_wav downmix error >= 1e-5: expected={expected_mono}, got={mono}"
            );
        }

        // Verify disk write/read round-trip via `write_wav_stereo_i24`.
        let tmp_path = std::env::temp_dir().join(format!(
            "glottis_test_stereo_i24_96k_{}.wav",
            std::process::id()
        ));
        write_wav_stereo_i24(&tmp_path, 96_000, frames).expect("write stereo i24 wav");
        let on_disk = read_wav(&tmp_path).expect("read stereo i24 wav");
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(on_disk.sample_rate, 96_000);
        assert_eq!(on_disk.samples.len(), frames.len());
        for (&[left, right], &mono) in frames.iter().zip(on_disk.samples.iter()) {
            let expected_mono = f32::midpoint(left, right);
            assert!((expected_mono - mono).abs() < 1e-5);
        }
    }

    #[test]
    fn decode_wav_sanitizes_nan_and_rejects_malformed_headers() {
        // Float32 WAV containing NaN, +Inf, and -Inf must decode cleanly to finite samples.
        let mut buf = Vec::new();
        encode_wav_f32(&mut buf, 44_100, &[0.25, 0.5, -0.5]).expect("encode f32");
        buf[44..48].copy_from_slice(&f32::NAN.to_le_bytes());
        buf[48..52].copy_from_slice(&f32::INFINITY.to_le_bytes());
        buf[52..56].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        let decoded = decode_wav(&buf).expect("decode f32 with non-finite samples");
        assert_eq!(decoded.samples, vec![0.0, 0.0, 0.0]);

        // Extreme chunk_size = u32::MAX must fail cleanly without overflow/panic.
        let mut overflow_wav = Vec::new();
        overflow_wav.extend_from_slice(b"RIFF");
        overflow_wav.extend_from_slice(&36u32.to_le_bytes());
        overflow_wav.extend_from_slice(b"WAVEfmt ");
        overflow_wav.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow_wav.extend_from_slice(&[0u8; 24]);
        assert!(decode_wav(&overflow_wav).is_err());

        // Extreme sample_rate = 1 Hz must be rejected.
        let mut low_sr = Vec::new();
        encode_wav_i16(&mut low_sr, 1, &[0.1, -0.1]).expect("encode low sr");
        assert!(decode_wav(&low_sr).is_err());

        // Unsupported format with empty data chunk must fail closed.
        let mut bad_fmt = Vec::new();
        encode_wav_i16(&mut bad_fmt, 44_100, &[]).expect("encode empty");
        bad_fmt[20..22].copy_from_slice(&999u16.to_le_bytes());
        assert!(decode_wav(&bad_fmt).is_err());

        // Encoding with u32::MAX sample_rate must saturate byte_rate instead of panicking.
        let mut max_sr_buf = Vec::new();
        encode_wav_i16(&mut max_sr_buf, u32::MAX, &[0.0]).expect("saturate byte_rate");
        assert_eq!(max_sr_buf.len(), 46);
    }
}
