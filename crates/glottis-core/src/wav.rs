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

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;

        if offset + chunk_size > bytes.len() {
            break;
        }
        let chunk = &bytes[offset..offset + chunk_size];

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
        offset += chunk_size + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing fmt chunk in WAV")
    })?;
    let channels = usize::from(num_channels.unwrap_or(0));
    let sr = sample_rate.unwrap_or(0);
    let bps = bits_per_sample.unwrap_or(0);
    let data = data_slice.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing data chunk in WAV")
    })?;

    if channels == 0 || sr == 0 || bps == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV format parameters",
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
                (1, 16) => {
                    f32::from(i16::from_le_bytes([ch_bytes[0], ch_bytes[1]])) / 32_768.0
                }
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
                    f32::from_le_bytes([ch_bytes[0], ch_bytes[1], ch_bytes[2], ch_bytes[3]])
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("unsupported WAV format={fmt} bits={bps}"),
                    ));
                }
            };
            sum += val;
        }
        samples.push((sum * inv_channels).clamp(-1.0, 1.0));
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
    let byte_rate: u32 = sample_rate * u32::from(block_align);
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
    let byte_rate: u32 = sample_rate * u32::from(block_align);
    let data_bytes: u32 = u32::try_from(samples.len() * 2)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "WAV payload exceeds 4 GiB"))?;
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
    let byte_rate: u32 = sample_rate * u32::from(block_align);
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
}
