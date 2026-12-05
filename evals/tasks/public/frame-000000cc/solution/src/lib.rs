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
    if buf.len() < 3 {
        return Err(Error::Short);
    }
    if buf[0] != 0x78 || buf[1] != 0x41 {
        return Err(Error::BadMagic);
    }
    let n = buf[2] as usize;
    let plen = n;
    let end = 3 + plen;
    if buf.len() < end + 2 {
        return Err(Error::Short);
    }
    if !check(&buf[..end], &buf[end..end + 2]) {
        return Err(Error::BadChecksum);
    }
    Ok(&buf[3..end])
}

fn check(data: &[u8], ck: &[u8]) -> bool {
    let c = data.iter().fold(0u16, |a, b| a.wrapping_add(*b as u16));
    ck == c.to_be_bytes()
}
