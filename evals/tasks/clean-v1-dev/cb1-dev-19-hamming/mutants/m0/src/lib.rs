pub fn hamming(a: &[u8], b: &[u8]) -> Option<u32> {
    
    Some(a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum())
}
