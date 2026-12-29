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

    fn check_root(&self) -> Result<(), String> {
        let meta = std::fs::symlink_metadata(&self.0).map_err(|e| format!("{}: {e}", self.0.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("{}: symbolic links are not allowed in a bundle", self.0.display()));
        }
        if !meta.is_dir() {
            return Err(format!("{}: not a folder", self.0.display()));
        }
        Ok(())
    }

    /// Resolves a bundle-relative path component by component, rejecting
    /// absolute paths, `.`/`..`/empty segments, and symlinks anywhere in the
    /// chain. Missing trailing components are allowed for create/rename.
    fn checked_path(&self, path: &str, allow_dot: bool) -> Result<PathBuf, String> {
        if allow_dot && path == "." {
            self.check_root()?;
            return Ok(self.0.clone());
        }
        // Stores rooted at "." pass "./name" paths; normalize the leading marker.
        let mut path = path;
        while let Some(rest) = path.strip_prefix("./") {
            path = rest;
        }
        if path.is_empty() || path.starts_with('/') || path.contains('\\') {
            return Err(format!("{path}: not a path inside the bundle"));
        }
        let parts: Vec<&str> = path.split('/').collect();
        for part in &parts {
            if part.is_empty() || *part == "." || *part == ".." {
                return Err(format!("{path}: not a path inside the bundle"));
            }
        }
        self.check_root()?;
        let mut cur = self.0.clone();
        for part in parts {
            cur.push(part);
            match std::fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(format!("{path}: symbolic links are not allowed in a bundle"));
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{path}: {e}")),
            }
        }
        Ok(cur)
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
        let target = self.checked_path(path, false)?;
        std::fs::read(target).map_err(|e| format!("{path}: {e}"))
    }

    fn files(&self, dir: &str) -> Result<Vec<String>, String> {
        let start = self.checked_path(dir, true)?;
        let mut out = Vec::new();
        walk(&start, "", &mut out)?;
        Ok(out)
    }

    fn read_chunks(&self, path: &str, sink: &mut dyn FnMut(&[u8])) -> Result<u64, String> {
        let target = self.checked_path(path, false)?;
        let mut f = std::fs::File::open(&target).map_err(|e| format!("{path}: {e}"))?;
        let mut buf = vec![0u8; 1 << 16];
        let mut size = 0u64;
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("{path}: {e}"))?;
            if n == 0 {
                return Ok(size);
            }
            sink(&buf[..n]);
            size = size.saturating_add(n as u64);
        }
    }

    fn digest(&self, path: &str) -> Result<(u64, [u8; 32]), String> {
        let mut h = Hasher::new();
        let size = self.read_chunks(path, &mut |chunk| h.update(chunk))?;
        Ok((size, h.finalize()))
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
        let to = self.checked_path(path, false)?;
        let dir = to.parent().ok_or_else(|| format!("{path}: no folder"))?.to_path_buf();
        let name = to.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{path}: no file name"))?;
        let tmp = dir.join(format!(".{name}.{}.tmp", new_id()));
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
        sync_dir(&dir)
    }

    fn append(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let target = self.checked_path(path, false)?;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(target).map_err(|e| format!("{path}: {e}"))?;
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
        let to = self.checked_path(path, false)?;
        let dir = to.parent().ok_or_else(|| format!("{path}: no folder"))?.to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{path}: {e}"))?;
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&to).map_err(|e| format!("{path}: {e}"))?;
        f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| format!("{path}: {e}"))?;
        sync_dir(&dir)
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), String> {
        let src = self.checked_path(from, false)?;
        let dest = self.checked_path(to, false)?;
        if dest.exists() {
            return Err(format!("{to}: already exists"));
        }
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{to}: {e}"))?;
        }
        std::fs::rename(&src, &dest).map_err(|e| format!("{from}: {e}"))
    }

    fn remove_dir(&self, dir: &str) -> Result<(), String> {
        let target = self.checked_path(dir, false)?;
        match std::fs::remove_dir_all(&target) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(format!("{dir}: {e}")),
            _ => Ok(()),
        }
    }

    fn exists(&self, path: &str) -> bool {
        self.checked_path(path, false).map(|p| p.exists()).unwrap_or(false)
    }

    fn locked(&self, f: &mut dyn FnMut() -> Result<(), String>) -> Result<(), String> {
        // flock(2) on Unix, as the Python harness's fcntl.flock: the two exclude each other.
        let lock_path = self.checked_path(".lock", false)?;
        let lock = std::fs::OpenOptions::new().create(true).append(true).open(lock_path).map_err(|e| format!(".lock: {e}"))?;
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
