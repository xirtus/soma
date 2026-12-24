// SPDX-License-Identifier: Apache-2.0
//! Minimal dependency-free RGBA PNG encoder for `--snapshot <output.png>`.

use std::fs;
use std::path::Path;

/// Compute IEEE 802.3 CRC-32 used by PNG chunks.
fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Compute Adler-32 checksum used by the zlib trailer.
fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode an RGBA8 buffer (row-major, top-to-bottom) as a valid PNG using stored zlib blocks.
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_string());
    }
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| "image width overflow".to_string())?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "image size overflow".to_string())?;
    if rgba.len() != expected {
        return Err(format!(
            "RGBA buffer length mismatch: got {}, expected {}",
            rgba.len(),
            expected
        ));
    }

    // Scanlines with filter byte 0 (None) at the start of every row.
    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    // Wrap raw scanlines in a zlib stream of uncompressed DEFLATE (BTYPE=00) blocks.
    let max_block = u16::MAX as usize;
    let num_blocks = raw.len().div_ceil(max_block).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + num_blocks * 5 + 4);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    for i in 0..num_blocks {
        let end = (offset + max_block).min(raw.len());
        let chunk = &raw[offset..end];
        let bfinal = u8::from(i + 1 == num_blocks);
        let len = chunk.len() as u16;
        let nlen = !len;
        zlib.push(bfinal);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&nlen.to_le_bytes());
        zlib.extend_from_slice(chunk);
        offset = end;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, standard framing
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

/// Write an RGBA8 image buffer to `path` as a PNG file, creating parent directories if needed.
pub fn write_png_rgba(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let png = encode_png_rgba(width, height, rgba)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, png).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_and_adler32_match_vectors() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn encode_png_rgba_writes_valid_structure() {
        let rgba = [
            255, 0, 0, 255, 0, 255, 0, 255, //
            0, 0, 255, 255, 10, 20, 30, 128,
        ];
        let png = encode_png_rgba(2, 2, &rgba).expect("valid 2x2 PNG");
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        let w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
        assert_eq!((w, h), (2, 2));
        assert_eq!(png[24], 8);
        assert_eq!(png[25], 6);
        // Verify trailing IEND chunk and its CRC.
        let end = png.len();
        assert_eq!(&png[end - 12..end - 8], &[0, 0, 0, 0]);
        assert_eq!(&png[end - 8..end - 4], b"IEND");
        let iend_crc = u32::from_be_bytes([png[end - 4], png[end - 3], png[end - 2], png[end - 1]]);
        assert_eq!(iend_crc, crc32(b"IEND"));
    }

    #[test]
    fn encode_png_rgba_rejects_bad_length() {
        assert!(encode_png_rgba(2, 2, &[0u8; 15]).is_err());
        assert!(encode_png_rgba(0, 2, &[]).is_err());
    }
}
