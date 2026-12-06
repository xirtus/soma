// SPDX-License-Identifier: Apache-2.0
//! A bundle on a std filesystem.

use crate::blake3::Hasher;
use crate::bundle::Fs;
use crate::epoch::FsMut;
use std::io::Write;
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

fn sync_dir(dir: &Path) -> Result<(), String> {
    // Directories cannot be opened for syncing on every platform; where they
    // can, make the rename itself durable.
    match std::fs::File::open(dir) {
        Ok(d) => {
            let _ = d.sync_all();
            Ok(())
        }
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

impl FsMut for Dir {
    fn replace(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let to = self.0.join(path);
        let dir = to.parent().ok_or_else(|| format!("{path}: no folder"))?;
        let name = to.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{path}: no file name"))?;
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        let res = (|| {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            std::fs::rename(&tmp, &to)
        })();
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{path}: {e}"));
        }
        sync_dir(dir)
    }

    fn append(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(self.0.join(path)).map_err(|e| format!("{path}: {e}"))?;
        // Platforms without file locks (some SexOS targets) append unlocked: one
        // short write of a whole line in append mode.
        if let Err(e) = f.lock() {
            if e.kind() != std::io::ErrorKind::Unsupported {
                return Err(format!("{path}: {e}"));
            }
        }
        f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| format!("{path}: {e}"))
    }

    fn create(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let to = self.0.join(path);
        let dir = to.parent().ok_or_else(|| format!("{path}: no folder"))?;
        std::fs::create_dir_all(dir).map_err(|e| format!("{path}: {e}"))?;
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&to).map_err(|e| format!("{path}: {e}"))?;
        f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| format!("{path}: {e}"))?;
        sync_dir(dir)
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), String> {
        let dest = self.0.join(to);
        if dest.exists() {
            return Err(format!("{to}: already exists"));
        }
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{to}: {e}"))?;
        }
        std::fs::rename(self.0.join(from), &dest).map_err(|e| format!("{from}: {e}"))
    }

    fn remove_dir(&self, dir: &str) -> Result<(), String> {
        match std::fs::remove_dir_all(self.0.join(dir)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(format!("{dir}: {e}")),
            _ => Ok(()),
        }
    }

    fn exists(&self, path: &str) -> bool {
        self.0.join(path).exists()
    }

    fn locked(&self, f: &mut dyn FnMut() -> Result<(), String>) -> Result<(), String> {
        // flock(2) on Unix, as the Python harness's fcntl.flock: the two exclude each other.
        let lock = std::fs::OpenOptions::new().create(true).append(true).open(self.0.join(".lock")).map_err(|e| format!(".lock: {e}"))?;
        match lock.lock() {
            Ok(()) => {
                let out = f();
                let _ = lock.unlock();
                out
            }
            // No file locks on this platform (some SexOS targets): one writer is assumed.
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => f(),
            Err(e) => Err(format!(".lock: {e}")),
        }
    }
}

/// The time now as RFC 3339 UTC, to the second, as the harness writes it.
pub fn now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// A fresh record id: 32 hex digits from the clock, the process and a counter.
pub fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut h = Hasher::new();
    h.update(&nanos.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    h.update(&COUNT.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    h.update(&(&COUNT as *const AtomicU64 as usize).to_le_bytes());
    h.finalize()[..16].iter().map(|b| format!("{b:02x}")).collect()
}
