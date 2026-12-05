//! Wire frame decoder.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The buffer ends before the frame does (or the length field is impossibly small).
    Short,
    /// The first two bytes are not the magic.
    BadMagic,
    /// The frame is complete but its checksum is wrong.
    BadChecksum,
}

/// Decode the frame at the start of `buf` and return its payload.
pub fn decode(buf: &[u8]) -> Result<&[u8], Error> {
    if buf.len() < 4 {
        return Err(Error::Short);
    }
    if buf[0] != 0xf0 || buf[1] != 0xfb {
        return Err(Error::BadMagic);
    }
    let n = u16::from_be_bytes([buf[2], buf[3]]) as usize;
    let plen = n;
    let end = 4 + plen;
    if buf.len() < end + 1 {
        return Err(Error::Short);
    }
    if !check(&buf[..end], &buf[end..end + 1]) {
        return Err(Error::BadChecksum);
    }
    Ok(&buf[4..end])
}

fn check(data: &[u8], ck: &[u8]) -> bool {
    let c = data.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    ck == [c]
}
