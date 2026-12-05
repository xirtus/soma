// SPDX-License-Identifier: Apache-2.0
//! A bundle on a std filesystem.

use crate::blake3::Hasher;
use crate::bundle::Fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The folder a bundle lives in.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(root: impl AsRef<Path>) -> Dir {
        Dir(root.as_ref().to_path_buf())
    }
}

fn walk(dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<(), String> {
    let list = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in list {
        let e = e.map_err(|e| format!("{}: {e}", dir.display()))?;
        let name = e.file_name().into_string().map_err(|_| format!("{}: a file name is not UTF-8", dir.display()))?;
        let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        let kind = e.file_type().map_err(|e| format!("{rel}: {e}"))?;
        if kind.is_symlink() {
            return Err(format!("{rel}: symbolic links are not allowed in a bundle"));
        } else if kind.is_dir() {
            walk(&e.path(), &rel, out)?;
        } else if kind.is_file() {
            out.push(rel);
        }
    }
    Ok(())
}

impl Fs for Dir {
    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        std::fs::read(self.0.join(path)).map_err(|e| format!("{path}: {e}"))
    }

    fn files(&self, dir: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        walk(&self.0.join(dir), "", &mut out)?;
        Ok(out)
    }

    fn digest(&self, path: &str) -> Result<(u64, [u8; 32]), String> {
        let mut f = std::fs::File::open(self.0.join(path)).map_err(|e| format!("{path}: {e}"))?;
        let (mut h, mut size, mut buf) = (Hasher::new(), 0u64, vec![0u8; 1 << 16]);
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("{path}: {e}"))?;
            if n == 0 {
                return Ok((size, h.finalize()));
            }
            h.update(&buf[..n]);
            size += n as u64;
        }
    }
}
