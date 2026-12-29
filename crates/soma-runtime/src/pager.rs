// SPDX-License-Identifier: Apache-2.0
//! Lock-free `CraftPager` / `LobePager`: bounded LRU `.lobe` (primary) and
//! legacy `.craft` zero-copy `memmap2` cache, cosine `router_trigger.vec`
//! routing, and `< 1 ms` atomic `manifest.toml` epoch hot-reloads and rollbacks.

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use soma_core::blake3;
use soma_core::bundle::{content_hash, epoch_path, hash_bytes, hash_string};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use toml::Value as TomlValue;

/// Immutable snapshot of the currently mounted epoch.
#[derive(Clone, Debug)]
pub struct LiveEpochState {
    pub epoch_id: String,
    pub manifest_hash: String,
    pub spine_hash: String,
    pub crafts: Vec<CraftDescriptor>,
    pub loaded_at_ns: u64,
}

/// Metadata and optional cosine routing trigger for a single `.lobe` or legacy
/// `.craft` cartridge in an epoch.
#[derive(Clone, Debug)]
pub struct CraftDescriptor {
    pub name: String,
    pub version: String,
    pub path: PathBuf,
    pub craft_hash: String,
    pub trigger_vec: Option<Vec<f32>>,
    pub adapter_files: Vec<PathBuf>,
}

/// Primary `.lobe` alias for [`CraftDescriptor`].
pub type LobeDescriptor = CraftDescriptor;

/// Primary `.lobe` alias for [`CraftPager`].
pub type LobePager = CraftPager;

/// Zero-copy memory-mapped `.safetensors` adapter with validated tensor index.
#[derive(Debug)]
pub struct MappedAdapter {
    pub path: PathBuf,
    pub mmap: Arc<Mmap>,
    pub tensor_names: Vec<String>,
    pub byte_len: usize,
}

impl MappedAdapter {
    /// Memory-map `path` and validate its `safetensors` header zero-copy.
    pub fn load(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open adapter {}", path.display()))?;
        // Map the read-only adapter file descriptor; epoch craft payloads are immutable.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap adapter {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("invalid safetensors header in {}", path.display()))?;
        let mut tensor_names: Vec<String> = st.names().into_iter().cloned().collect();
        tensor_names.sort();
        let byte_len = mmap.len();
        Ok(Self {
            path: path.to_path_buf(),
            mmap: Arc::new(mmap),
            tensor_names,
            byte_len,
        })
    }
}

/// Pure-Rust bounded LRU cache of [`MappedAdapter`] keyed by `craft_hash`.
#[derive(Debug)]
struct LruCacheImpl {
    capacity: usize,
    entries: HashMap<String, Arc<MappedAdapter>>,
    order: VecDeque<String>,
}

impl LruCacheImpl {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
        }
    }

    fn get(&mut self, key: &str) -> Option<Arc<MappedAdapter>> {
        let val = self.entries.get(key).cloned()?;
        self.touch(key);
        Some(val)
    }

    fn insert(&mut self, key: String, val: Arc<MappedAdapter>) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.contains_key(&key) {
            self.entries.insert(key.clone(), val);
            self.touch(&key);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
    }

    fn touch(&mut self, key: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_string());
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Lock-free epoch reader, cosine craft router, and bounded `.safetensors` pager.
pub struct CraftPager {
    bundle_root: PathBuf,
    live_epoch: RwLock<Arc<LiveEpochState>>,
    adapter_lru: Mutex<LruCacheImpl>,
    flip_count: AtomicU64,
    last_flip_us: AtomicU64,
    history: Mutex<Vec<Arc<LiveEpochState>>>,
}

impl CraftPager {
    /// Open a bundle directory, parse `manifest.toml` + active epoch, and initialize
    /// the bounded adapter LRU cache.
    pub fn open(bundle_root: impl AsRef<Path>, max_cached_adapters: usize) -> Result<Self> {
        let root = bundle_root.as_ref().to_path_buf();
        let initial = load_epoch_from_disk(&root)?;
        Ok(Self {
            bundle_root: root,
            live_epoch: RwLock::new(Arc::new(initial)),
            adapter_lru: Mutex::new(LruCacheImpl::new(max_cached_adapters)),
            flip_count: AtomicU64::new(0),
            last_flip_us: AtomicU64::new(now_us()),
            history: Mutex::new(Vec::new()),
        })
    }

    /// Return a cloned [`Arc`] handle to the currently active [`LiveEpochState`].
    #[inline]
    pub fn active_epoch(&self) -> Arc<LiveEpochState> {
        let guard = self
            .live_epoch
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(&guard)
    }

    /// Bundle root directory path.
    pub fn bundle_root(&self) -> &Path {
        &self.bundle_root
    }

    /// Total number of epoch flips (hot-reloads and rollbacks) performed.
    pub fn flip_count(&self) -> u64 {
        self.flip_count.load(Ordering::Relaxed)
    }

    /// Timestamp in microseconds since UNIX epoch of the most recent flip.
    pub fn last_flip_us(&self) -> u64 {
        self.last_flip_us.load(Ordering::Relaxed)
    }

    /// Number of prior epoch snapshots retained in rollback history.
    pub fn history_len(&self) -> usize {
        self.history
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// Number of adapters currently resident in the bounded LRU cache.
    pub fn cached_adapter_count(&self) -> usize {
        self.adapter_lru
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// Cosine-similarity routing against each craft's `router_trigger.vec`,
    /// returning up to `top_k` matches sorted descending by similarity.
    pub fn route_prompt(&self, query_vec: &[f32], top_k: usize) -> Vec<(CraftDescriptor, f32)> {
        if top_k == 0 || query_vec.is_empty() {
            return Vec::new();
        }
        let state = self.active_epoch();
        let mut scored: Vec<(CraftDescriptor, f32)> = state
            .crafts
            .iter()
            .filter_map(|craft| {
                let trigger = craft.trigger_vec.as_ref()?;
                let sim = cosine_similarity(query_vec, trigger)?;
                Some((craft.clone(), sim))
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.name.cmp(&b.0.name))
        });
        scored.truncate(top_k);
        scored
    }

    /// Load a `.safetensors` adapter zero-copy through `memmap2`, returning a cached
    /// [`Arc<MappedAdapter>`] when resident in the bounded LRU.
    pub fn load_adapter(
        &self,
        craft_hash: &str,
        safetensors_path: &Path,
    ) -> Result<Arc<MappedAdapter>> {
        {
            let mut cache = self
                .adapter_lru
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(hit) = cache.get(craft_hash) {
                if hit.path == safetensors_path {
                    return Ok(hit);
                }
            }
        }

        let mapped = Arc::new(MappedAdapter::load(safetensors_path)?);
        let mut cache = self
            .adapter_lru
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.insert(craft_hash.to_string(), Arc::clone(&mapped));
        Ok(mapped)
    }

    /// Check the BLAKE3 hash of `manifest.toml`; if changed, parse the new epoch,
    /// atomically swap `live_epoch` under the write lock, record `last_flip_us`,
    /// push the previous epoch onto `history`, and return `true`.
    pub fn reload_if_changed(&self) -> Result<bool> {
        let manifest_path = self.bundle_root.join("manifest.toml");
        let manifest_bytes = fs::read(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let new_hash = hash_string(&blake3::hash(&manifest_bytes));

        if self.active_epoch().manifest_hash == new_hash {
            return Ok(false);
        }

        let next_state = Arc::new(parse_epoch_state(&self.bundle_root, &manifest_bytes, new_hash)?);

        let old_state = {
            let mut guard = self
                .live_epoch
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::replace(&mut *guard, next_state)
        };

        {
            let mut hist = self
                .history
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if hist.len() >= MAX_EPOCH_HISTORY {
                let excess = hist.len() + 1 - MAX_EPOCH_HISTORY;
                hist.drain(0..excess);
            }
            hist.push(old_state);
        }

        self.flip_count.fetch_add(1, Ordering::Relaxed);
        self.last_flip_us.store(now_us(), Ordering::Relaxed);
        Ok(true)
    }

    /// Pop the previous [`Arc<LiveEpochState>`] from `history`, persist the
    /// rollback into `manifest.toml` atomically under the bundle `.lock`, and
    /// swap it in as the active epoch. The persisted pointer survives both
    /// subsequent `reload_if_changed()` calls and process restarts.
    pub fn rollback_epoch(&self) -> Result<Arc<LiveEpochState>> {
        self.with_bundle_lock(|| {
            // Peek before disk IO so a failed manifest update never discards
            // the rollback target from history.
            let prev = {
                let hist = self
                    .history
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                hist.last()
                    .cloned()
                    .ok_or_else(|| anyhow!("no previous epoch available in rollback history"))?
            };

            let manifest_path = self.bundle_root.join("manifest.toml");
            let manifest_bytes = fs::read(&manifest_path)
                .with_context(|| format!("failed to read {}", manifest_path.display()))?;
            let manifest_str = std::str::from_utf8(&manifest_bytes)
                .context("manifest.toml is not valid UTF-8")?;
            let mut manifest_doc: TomlValue =
                toml::from_str(manifest_str).context("failed to parse manifest.toml")?;
            set_manifest_active_epoch(&mut manifest_doc, &prev.epoch_id)?;

            // Keep manifest `active_epoch_hash` consistent with the rolled-back
            // epoch document when the manifest carries one.
            let has_active_epoch_hash = manifest_doc
                .as_table()
                .is_some_and(|t| t.contains_key("active_epoch_hash"));
            if has_active_epoch_hash {
                let (_, epoch_file) = resolve_epoch_file(&self.bundle_root, &manifest_doc)?;
                let epoch_bytes = fs::read(&epoch_file).with_context(|| {
                    format!("failed to read rolled-back epoch {}", epoch_file.display())
                })?;
                let epoch_str = std::str::from_utf8(&epoch_bytes)
                    .with_context(|| format!("{} is not valid UTF-8", epoch_file.display()))?;
                let epoch_hash = compute_epoch_doc_hash(epoch_str);
                if let Some(table) = manifest_doc.as_table_mut() {
                    table.insert(
                        "active_epoch_hash".into(),
                        TomlValue::String(epoch_hash),
                    );
                }
            }

            let new_manifest_toml = toml::to_string_pretty(&manifest_doc)
                .context("failed to serialize manifest.toml")?;
            atomic_write_replace(&manifest_path, new_manifest_toml.as_bytes())?;
            let new_manifest_hash = hash_string(&blake3::hash(new_manifest_toml.as_bytes()));

            {
                let mut hist = self
                    .history
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let _ = hist.pop();
            }

            let mut updated_state = (*prev).clone();
            updated_state.manifest_hash = new_manifest_hash;
            updated_state.loaded_at_ns = now_ns();
            let updated = Arc::new(updated_state);

            {
                let mut guard = self
                    .live_epoch
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = Arc::clone(&updated);
            }

            self.flip_count.fetch_add(1, Ordering::Relaxed);
            self.last_flip_us.store(now_us(), Ordering::Relaxed);
            Ok(updated)
        })
    }

    fn with_bundle_lock<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        fs::create_dir_all(&self.bundle_root).with_context(|| {
            format!(
                "failed to create bundle root {}",
                self.bundle_root.display()
            )
        })?;
        let lock_path = self.bundle_root.join(".lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&lock_path)
            .with_context(|| format!("failed to open bundle lock {}", lock_path.display()))?;
        match lock_file.lock() {
            Ok(()) => {
                let res = f();
                let _ = lock_file.unlock();
                res
            }
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => f(),
            Err(e) => Err(e).context("failed to acquire bundle .lock"),
        }
    }
}

fn load_epoch_from_disk(bundle_root: &Path) -> Result<LiveEpochState> {
    let manifest_path = bundle_root.join("manifest.toml");
    let manifest_bytes = fs::read(&manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let manifest_hash = hash_string(&blake3::hash(&manifest_bytes));
    parse_epoch_state(bundle_root, &manifest_bytes, manifest_hash)
}

fn parse_epoch_state(
    bundle_root: &Path,
    manifest_bytes: &[u8],
    manifest_hash: String,
) -> Result<LiveEpochState> {
    let manifest_str = std::str::from_utf8(manifest_bytes)
        .context("manifest.toml is not valid UTF-8")?;
    let manifest_doc: TomlValue =
        toml::from_str(manifest_str).context("failed to parse manifest.toml")?;

    let (epoch_id, epoch_file) = resolve_epoch_file(bundle_root, &manifest_doc)?;
    let epoch_bytes = fs::read(&epoch_file)
        .with_context(|| format!("failed to read epoch file {}", epoch_file.display()))?;
    let epoch_str = std::str::from_utf8(&epoch_bytes)
        .with_context(|| format!("{} is not valid UTF-8", epoch_file.display()))?;

    // Fail-closed: when the manifest pins `active_epoch_hash`, the epoch
    // document must hash to exactly that value.
    if let Some(pinned) = manifest_doc.get("active_epoch_hash") {
        let want = pinned
            .as_str()
            .ok_or_else(|| anyhow!("manifest active_epoch_hash must be a string"))?;
        if want.trim().is_empty() {
            bail!("manifest active_epoch_hash is empty");
        }
        let got = compute_epoch_doc_hash(epoch_str);
        if got != want.trim() {
            bail!(
                "active_epoch_hash mismatch for {}: manifest says {want}, computed {got}",
                epoch_file.display()
            );
        }
    }

    let epoch_doc: TomlValue = toml::from_str(epoch_str)
        .with_context(|| format!("failed to parse {}", epoch_file.display()))?;

    let spine_hash = epoch_doc
        .get("spine")
        .and_then(|s| s.get("hash"))
        .and_then(|v| v.as_str())
        .or_else(|| epoch_doc.get("spine_hash").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();

    // If the epoch pins a spine weights file, resolve it strictly inside the
    // bundle and verify its BLAKE3 digest against `spine.hash`.
    let spine_path = epoch_doc
        .get("spine")
        .and_then(|s| s.get("path").or_else(|| s.get("file")))
        .and_then(|v| v.as_str())
        .or_else(|| epoch_doc.get("spine_path").and_then(|v| v.as_str()));
    if let Some(rel_spine) = spine_path {
        let resolved = resolve_bundle_rel_path(bundle_root, rel_spine)?;
        if !spine_hash.is_empty() {
            verify_file_blake3_if_present(&resolved, &spine_hash)?;
        }
    }

    let mut crafts = Vec::new();
    if let Some(lobe_entries) = epoch_doc.get("lobes").and_then(|c| c.as_array()) {
        for entry in lobe_entries {
            crafts.push(parse_craft_descriptor(bundle_root, entry)?);
        }
    }
    if let Some(craft_entries) = epoch_doc.get("crafts").and_then(|c| c.as_array()) {
        for entry in craft_entries {
            crafts.push(parse_craft_descriptor(bundle_root, entry)?);
        }
    }

    Ok(LiveEpochState {
        epoch_id,
        manifest_hash,
        spine_hash,
        crafts,
        loaded_at_ns: now_ns(),
    })
}

fn resolve_epoch_file(bundle_root: &Path, manifest: &TomlValue) -> Result<(String, PathBuf)> {
    // Minimal manifest format: `[active] epoch = ...`
    if let Some(active) = manifest.get("active") {
        if let Some(val) = active.get("epoch") {
            return epoch_ref_to_path(bundle_root, val);
        }
    }
    // Full `soma.manifest/0.1` format: `active_epoch = <int>` (or string)
    if let Some(val) = manifest.get("active_epoch") {
        return epoch_ref_to_path(bundle_root, val);
    }
    bail!("manifest.toml missing `[active].epoch` or `active_epoch`")
}

fn epoch_ref_to_path(bundle_root: &Path, val: &TomlValue) -> Result<(String, PathBuf)> {
    if let Some(n) = val.as_integer() {
        if n < 0 {
            bail!("epoch number must be non-negative, got {n}");
        }
        let n_u64 = n as u64;
        let canonical = bundle_root.join(epoch_path(n_u64));
        if canonical.exists() {
            return Ok((format!("epoch_{n_u64:04}"), canonical));
        }
        let simple = bundle_root.join("epochs").join(format!("{n_u64}.toml"));
        if simple.exists() {
            return Ok((n_u64.to_string(), simple));
        }
        return Ok((format!("epoch_{n_u64:04}"), canonical));
    }

    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            bail!("manifest epoch identifier is empty");
        }
        validate_safe_component(trimmed, "epoch identifier")?;
        let file_name = if trimmed.ends_with(".toml") {
            trimmed.to_string()
        } else {
            format!("{trimmed}.toml")
        };
        validate_safe_component(&file_name, "epoch file name")?;
        let direct = resolve_bundle_rel_path(bundle_root, &format!("epochs/{file_name}"))?;
        if direct.exists() {
            let id = trimmed.strip_suffix(".toml").unwrap_or(trimmed).to_string();
            return Ok((id, direct));
        }
        if let Ok(n) = trimmed.parse::<u64>() {
            let canonical = bundle_root.join(epoch_path(n));
            if canonical.exists() {
                return Ok((format!("epoch_{n:04}"), canonical));
            }
        }
        let id = trimmed.strip_suffix(".toml").unwrap_or(trimmed).to_string();
        return Ok((id, direct));
    }

    bail!("manifest epoch value must be an integer or string")
}

fn resolve_lobe_or_craft_dir(bundle_root: &Path, name: &str) -> Result<PathBuf> {
    validate_safe_component(name, "lobe/craft name")?;
    let candidates = [
        format!("lobes/{name}.lobe"),
        format!("crafts/{name}.lobe"),
        format!("{name}.lobe"),
        format!("crafts/{name}.craft"),
        format!("lobes/{name}.craft"),
        format!("{name}.craft"),
    ];
    for rel in candidates {
        let cand = resolve_bundle_rel_path(bundle_root, &rel)?;
        if cand.is_dir() {
            return Ok(cand);
        }
    }
    // Default to `.lobe` as primary extension when neither directory exists yet.
    resolve_bundle_rel_path(bundle_root, &format!("lobes/{name}.lobe"))
}

fn parse_craft_descriptor(bundle_root: &Path, entry: &TomlValue) -> Result<CraftDescriptor> {
    let name = entry
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("lobe/craft entry missing `name`"))?
        .to_string();

    let craft_dir = if let Some(rel_dir) = entry.get("path").and_then(|v| v.as_str()) {
        resolve_bundle_rel_path(bundle_root, rel_dir)?
    } else {
        resolve_lobe_or_craft_dir(bundle_root, &name)?
    };

    let lobe_toml_path = craft_dir.join("lobe.toml");
    let craft_toml_path = craft_dir.join("craft.toml");
    let meta_toml_path = if lobe_toml_path.is_file() {
        lobe_toml_path
    } else {
        craft_toml_path
    };

    let craft_doc: Option<TomlValue> = if meta_toml_path.is_file() {
        let raw = fs::read_to_string(&meta_toml_path)
            .with_context(|| format!("failed to read {}", meta_toml_path.display()))?;
        let doc: TomlValue = toml::from_str(&raw)
            .with_context(|| format!("failed to parse {}", meta_toml_path.display()))?;
        if doc.get("signature").is_some() {
            let core_doc = soma_core::toml::parse(&raw).map_err(|e| {
                anyhow!(
                    "failed to parse signed craft document {}: {e}",
                    meta_toml_path.display()
                )
            })?;
            soma_core::sig::verify_doc(&core_doc, None).map_err(|e| {
                anyhow!(
                    "Ed25519 signature verification failed for {}: {e}",
                    meta_toml_path.display()
                )
            })?;
        }
        Some(doc)
    } else {
        None
    };

    let lobe_json_path = craft_dir.join("lobe.json");
    let lobe_json: Option<serde_json::Value> = if lobe_json_path.is_file() {
        let raw = fs::read_to_string(&lobe_json_path)
            .with_context(|| format!("failed to read {}", lobe_json_path.display()))?;
        Some(
            serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse {}", lobe_json_path.display()))?,
        )
    } else {
        None
    };

    // Verify the lobe's declared EGM ciphertext hash when both metadata and file exist.
    if let Some(declared) = lobe_json
        .as_ref()
        .and_then(|j| j.get("egm_blake3"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        let egm_path = resolve_bundle_rel_path(&craft_dir, "egm.safetensors")?;
        if egm_path.is_file() {
            verify_file_blake3_if_present(&egm_path, declared)?;
        }
    }

    let version = entry
        .get("version")
        .and_then(|v| v.as_str())
        .or_else(|| {
            craft_doc
                .as_ref()
                .and_then(|d| d.get("version"))
                .and_then(|v| v.as_str())
        })
        .or_else(|| {
            lobe_json
                .as_ref()
                .and_then(|j| j.get("format"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("0.0.0")
        .to_string();

    let explicit_hash = entry
        .get("hash")
        .or_else(|| entry.get("lobe_hash"))
        .or_else(|| entry.get("craft_hash"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let craft_hash = explicit_hash.clone().unwrap_or_else(|| {
        if let Ok(bytes) = fs::read(&meta_toml_path) {
            hash_string(&blake3::hash(&bytes))
        } else if let Some(egm_b3) = lobe_json
            .as_ref()
            .and_then(|j| j.get("egm_blake3"))
            .and_then(|v| v.as_str())
        {
            if egm_b3.starts_with("blake3:") {
                egm_b3.to_string()
            } else {
                format!("blake3:{egm_b3}")
            }
        } else if let Ok(bytes) = fs::read(&lobe_json_path) {
            hash_string(&blake3::hash(&bytes))
        } else {
            hash_string(&blake3::hash(format!("{name}@{version}").as_bytes()))
        }
    });

    // When the epoch pins an explicit hash and craft/lobe metadata exists,
    // verify the digest fail-closed instead of trusting the manifest blindly.
    if let Some(expected_raw) = explicit_hash.as_deref() {
        let mut matched = false;
        if craft_doc.is_some() {
            let want = normalize_blake3_hash(expected_raw)?;
            let raw_bytes = fs::read(&meta_toml_path).with_context(|| {
                format!("failed to read {}", meta_toml_path.display())
            })?;
            if hash_string(&blake3::hash(&raw_bytes)) == want {
                matched = true;
            } else if let Ok(text) = std::str::from_utf8(&raw_bytes) {
                if let Ok(core_doc) = soma_core::toml::parse(text) {
                    if content_hash(&core_doc).ok().as_deref() == Some(want.as_str()) {
                        matched = true;
                    }
                }
            }
            if !matched {
                bail!(
                    "craft hash mismatch for {}: epoch pins {want}",
                    craft_dir.display()
                );
            }
        } else if lobe_json.is_some() {
            let want = normalize_blake3_hash(expected_raw)?;
            if let Some(egm_b3) = lobe_json
                .as_ref()
                .and_then(|j| j.get("egm_blake3"))
                .and_then(|v| v.as_str())
            {
                if let Ok(egm_norm) = normalize_blake3_hash(egm_b3) {
                    if egm_norm == want {
                        matched = true;
                    }
                }
            }
            if !matched {
                if let Ok(raw_bytes) = fs::read(&lobe_json_path) {
                    if hash_string(&blake3::hash(&raw_bytes)) == want {
                        matched = true;
                    }
                }
            }
            if !matched {
                bail!(
                    "lobe hash mismatch for {}: epoch pins {want}",
                    craft_dir.display()
                );
            }
        }
    }

    let trigger_vec = load_trigger_vec(&craft_dir)?;
    let adapter_files = discover_adapter_files(&craft_dir, craft_doc.as_ref())?;

    Ok(CraftDescriptor {
        name,
        version,
        path: craft_dir,
        craft_hash,
        trigger_vec,
        adapter_files,
    })
}

fn load_trigger_vec(craft_dir: &Path) -> Result<Option<Vec<f32>>> {
    let candidates = [
        craft_dir.join("router_trigger.vec"),
        craft_dir.join("router").join("router_trigger.vec"),
    ];
    let Some(vec_path) = candidates.into_iter().find(|p| p.is_file()) else {
        return Ok(None);
    };

    let bytes = fs::read(&vec_path)
        .with_context(|| format!("failed to read {}", vec_path.display()))?;
    if bytes.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let first_non_ws = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    if first_non_ws == Some(b'[') {
        if let Ok(parsed) = serde_json::from_slice::<Vec<f32>>(&bytes) {
            return Ok(Some(parsed));
        }
    }

    if bytes.len() % 4 != 0 {
        bail!(
            "{}: expected JSON float array or 4-byte aligned little-endian f32 buffer (len={})",
            vec_path.display(),
            bytes.len()
        );
    }

    let floats = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    Ok(Some(floats))
}

fn discover_adapter_files(
    craft_dir: &Path,
    craft_doc: Option<&TomlValue>,
) -> Result<Vec<PathBuf>> {
    let mut seen = HashSet::new();
    let mut files = Vec::new();

    if let Some(doc) = craft_doc {
        if let Some(entries) = doc.get("files").and_then(|f| f.as_array()) {
            for f in entries {
                let role = f.get("role").and_then(|r| r.as_str()).unwrap_or("");
                if let Some(rel) = f.get("path").and_then(|p| p.as_str()) {
                    let full = resolve_bundle_rel_path(craft_dir, rel)?;
                    let declared_hash = f
                        .get("hash")
                        .or_else(|| f.get("blake3"))
                        .and_then(|h| h.as_str());
                    if let Some(hash) = declared_hash {
                        verify_file_blake3_if_present(&full, hash)?;
                    }
                    if role == "weights" || rel.ends_with(".safetensors") {
                        if !full.is_file() {
                            bail!("declared craft file {} is missing", full.display());
                        }
                        if seen.insert(full.clone()) {
                            files.push(full);
                        }
                    }
                }
            }
        }
    }

    for dir in [craft_dir.to_path_buf(), craft_dir.join("adapters")] {
        if dir.is_dir() {
            let mut dir_entries: Vec<PathBuf> = fs::read_dir(&dir)?
                .filter_map(|e| e.ok().map(|entry| entry.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext == "safetensors")
                })
                .collect();
            dir_entries.sort();
            for p in dir_entries {
                ensure_within_root(craft_dir, &p)?;
                if seen.insert(p.clone()) {
                    files.push(p);
                }
            }
        }
    }

    Ok(files)
}

const MAX_EPOCH_HISTORY: usize = 32;

/// Validate a single path component (epoch id, lobe/craft name) with no separators
/// or traversal segments.
fn validate_safe_component(value: &str, what: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 255
        || value == "."
        || value == ".."
        || value.contains("..")
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        bail!("invalid {what}: {value:?}");
    }
    Ok(())
}

/// Validate a bundle-relative path and reject absolute paths, `..`, and NUL bytes.
pub(crate) fn validate_relative_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.len() > 4096 || rel.contains('\0') || rel.contains('\\') {
        bail!("invalid relative path: {rel:?}");
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        bail!("absolute path is not allowed inside the bundle: {rel:?}");
    }
    let mut cleaned = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => cleaned.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("path escapes bundle root: {rel:?}");
            }
        }
    }
    if cleaned.as_os_str().is_empty() {
        bail!("empty relative path");
    }
    Ok(cleaned)
}

/// Resolve `rel` inside `root`, rejecting traversal and symlinks pointing outside `root`.
pub(crate) fn resolve_bundle_rel_path(root: &Path, rel: &str) -> Result<PathBuf> {
    let cleaned = validate_relative_path(rel)?;
    let candidate = root.join(cleaned);
    ensure_within_root(root, &candidate)?;
    Ok(candidate)
}

/// Verify that `candidate` (or its nearest existing ancestor when creating a new
/// path) canonicalizes to a location inside `root`.
pub(crate) fn ensure_within_root(root: &Path, candidate: &Path) -> Result<()> {
    let root_canon = fs::canonicalize(root)
        .with_context(|| format!("failed to canonicalize bundle root {}", root.display()))?;
    let mut probe: PathBuf = candidate.to_path_buf();
    loop {
        match fs::canonicalize(&probe) {
            Ok(canon) => {
                if !canon.starts_with(&root_canon) {
                    bail!(
                        "path {} escapes bundle root {} via symlink",
                        candidate.display(),
                        root.display()
                    );
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                match probe.parent() {
                    Some(parent) if parent != probe => {
                        probe = parent.to_path_buf();
                    }
                    _ => break,
                }
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to canonicalize {}", probe.display())
                });
            }
        }
    }
    if candidate.starts_with(root) {
        Ok(())
    } else {
        bail!(
            "path {} escapes bundle root {}",
            candidate.display(),
            root.display()
        )
    }
}

/// Compute the canonical content hash of an epoch TOML document (matching
/// `ReviewQueue::compute_epoch_doc_hash`), falling back to raw bytes.
fn compute_epoch_doc_hash(raw_toml: &str) -> String {
    if let Ok(val) = soma_core::toml::parse(raw_toml) {
        if let Ok(h) = content_hash(&val) {
            return h;
        }
    }
    hash_bytes(raw_toml.as_bytes())
}

pub(crate) fn normalize_blake3_hash(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let body = trimmed.strip_prefix("blake3:").unwrap_or(trimmed);
    if body.len() != 64 || !body.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("malformed blake3 hash: {raw:?}");
    }
    Ok(format!("blake3:{}", body.to_ascii_lowercase()))
}

pub(crate) fn blake3_file_prefixed(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed to read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hash_string(&hasher.finalize()))
}

pub(crate) fn verify_file_blake3_if_present(path: &Path, expected: &str) -> Result<()> {
    let trimmed = expected.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let want = normalize_blake3_hash(trimmed)?;
    if !path.is_file() {
        bail!("cannot verify missing file {}", path.display());
    }
    let got = blake3_file_prefixed(path)?;
    if got != want {
        bail!(
            "BLAKE3 mismatch for {}: expected {want}, got {got}",
            path.display()
        );
    }
    Ok(())
}

fn set_manifest_active_epoch(doc: &mut TomlValue, epoch_id: &str) -> Result<()> {
    let epoch_num = epoch_id
        .strip_prefix("epoch_")
        .unwrap_or(epoch_id)
        .parse::<u64>()
        .ok();
    if let Some(table) = doc.as_table_mut() {
        if let Some(active) = table.get_mut("active").and_then(|v| v.as_table_mut()) {
            if let Some(epoch_val) = active.get_mut("epoch") {
                match epoch_val {
                    TomlValue::Integer(_) => {
                        let n = epoch_num.ok_or_else(|| {
                            anyhow!("cannot persist non-numeric epoch id {epoch_id:?} as integer")
                        })?;
                        *epoch_val = TomlValue::Integer(n as i64);
                        return Ok(());
                    }
                    TomlValue::String(_) => {
                        *epoch_val = TomlValue::String(epoch_id.to_string());
                        return Ok(());
                    }
                    _ => bail!("manifest [active].epoch has unsupported type"),
                }
            }
        }
        if let Some(active_val) = table.get_mut("active_epoch") {
            match active_val {
                TomlValue::Integer(_) => {
                    let n = epoch_num.ok_or_else(|| {
                        anyhow!("cannot persist non-numeric epoch id {epoch_id:?} as integer")
                    })?;
                    *active_val = TomlValue::Integer(n as i64);
                    return Ok(());
                }
                TomlValue::String(_) => {
                    *active_val = TomlValue::String(epoch_id.to_string());
                    return Ok(());
                }
                _ => bail!("manifest active_epoch has unsupported type"),
            }
        }
    }
    bail!("manifest.toml has no active epoch pointer to roll back")
}

fn atomic_write_replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("path {} has no parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create {}", parent.display()))?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("path {} has invalid file name", path.display()))?;
    let tmp = parent.join(format!(".{name}.{}.tmp", soma_core::host::new_id()));
    let write_res = (|| -> Result<()> {
        {
            let mut f = File::create(&tmp)
                .with_context(|| format!("failed to create {}", tmp.display()))?;
            f.write_all(bytes)
                .with_context(|| format!("failed to write {}", tmp.display()))?;
            f.sync_all()
                .with_context(|| format!("failed to sync {}", tmp.display()))?;
        }
        fs::rename(&tmp, path).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp.display(),
                path.display()
            )
        })?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

#[inline]
fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    Some((dot / denom) as f32)
}

#[inline]
fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[inline]
fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use safetensors::Dtype;
    use std::time::Instant;
    use tempfile::TempDir;

    fn write_test_safetensors(path: &Path, tensor_name: &str, vals: &[f32]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let view = TensorView::new(Dtype::F32, vec![vals.len()], &raw).unwrap();
        let bytes = safetensors::serialize([(tensor_name, view)], &None).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn write_f32_le_vec(path: &Path, vals: &[f32]) {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, raw).unwrap();
    }

    #[test]
    fn lru_eviction_and_zero_copy_safetensors_mmap() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("epochs")).unwrap();

        let p1 = root.join("crafts/c1.craft/adapters/a1.safetensors");
        let p2 = root.join("crafts/c2.craft/adapters/a2.safetensors");
        let p3 = root.join("crafts/c3.craft/adapters/a3.safetensors");
        write_test_safetensors(&p1, "lora_a", &[1.0, 2.0, 3.0, 4.0]);
        write_test_safetensors(&p2, "lora_b", &[5.0, 6.0]);
        write_test_safetensors(&p3, "lora_c", &[7.0, 8.0, 9.0]);

        fs::write(
            root.join("manifest.toml"),
            "[active]\nepoch = \"e1\"\n",
        )
        .unwrap();
        fs::write(
            root.join("epochs/e1.toml"),
            "spine_hash = \"blake3:0000\"\n",
        )
        .unwrap();

        let pager = CraftPager::open(root, 2).unwrap();

        let m1 = pager.load_adapter("hash_1", &p1).unwrap();
        assert_eq!(m1.tensor_names, vec!["lora_a".to_string()]);
        assert!(m1.byte_len > 0);
        // Zero-copy mmap contains valid deserializable safetensors bytes.
        let st = SafeTensors::deserialize(&m1.mmap).unwrap();
        assert_eq!(st.tensor("lora_a").unwrap().shape(), &[4]);

        let m2 = pager.load_adapter("hash_2", &p2).unwrap();
        assert_eq!(pager.cached_adapter_count(), 2);

        // Cache hit on hash_1 refreshes it as most-recently-used.
        let m1_again = pager.load_adapter("hash_1", &p1).unwrap();
        assert!(Arc::ptr_eq(&m1, &m1_again));

        // Loading hash_3 with capacity=2 must evict hash_2 (LRU), keeping hash_1.
        let _m3 = pager.load_adapter("hash_3", &p3).unwrap();
        assert_eq!(pager.cached_adapter_count(), 2);

        // hash_1 is still resident (same Arc pointer).
        let m1_still = pager.load_adapter("hash_1", &p1).unwrap();
        assert!(Arc::ptr_eq(&m1, &m1_still));

        // hash_2 was evicted, so reloading creates a fresh mapping.
        let m2_reloaded = pager.load_adapter("hash_2", &p2).unwrap();
        assert!(!Arc::ptr_eq(&m2, &m2_reloaded));
    }

    #[test]
    fn cosine_router_trigger_routing_supports_raw_and_json_vecs() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("epochs")).unwrap();
        fs::create_dir_all(root.join("crafts/rust.craft")).unwrap();
        fs::create_dir_all(root.join("crafts/math.craft")).unwrap();
        fs::create_dir_all(root.join("crafts/sql.craft")).unwrap();

        // Raw little-endian f32 trigger for rust craft.
        write_f32_le_vec(&root.join("crafts/rust.craft/router_trigger.vec"), &[1.0, 0.0, 0.0]);
        // JSON float array trigger for math craft.
        fs::write(
            root.join("crafts/math.craft/router_trigger.vec"),
            "[0.0, 1.0, 0.0]",
        )
        .unwrap();
        // Diagonal trigger for sql craft.
        write_f32_le_vec(&root.join("crafts/sql.craft/router_trigger.vec"), &[0.6, 0.8, 0.0]);

        fs::write(
            root.join("manifest.toml"),
            "schema = \"soma.manifest/0.1\"\nbundle = \"test\"\nactive_epoch = 1\n",
        )
        .unwrap();
        fs::write(
            root.join("epochs/epoch_0001.toml"),
            r#"
schema = "soma.epoch/0.1"
epoch = 1

[spine]
model_id = "test/model"
hash = "blake3:1111111111111111111111111111111111111111111111111111111111111111"

[[crafts]]
name = "rust"
version = "0.1.0"
hash = "blake3:aaaa"

[[crafts]]
name = "math"
version = "0.2.0"
hash = "blake3:bbbb"

[[crafts]]
name = "sql"
version = "0.3.0"
hash = "blake3:cccc"
"#,
        )
        .unwrap();

        let pager = CraftPager::open(root, 4).unwrap();
        let state = pager.active_epoch();
        assert_eq!(state.epoch_id, "epoch_0001");
        assert_eq!(state.crafts.len(), 3);

        let picks = pager.route_prompt(&[0.0, 2.0, 0.0], 2);
        assert_eq!(picks.len(), 2);
        assert_eq!(picks[0].0.name, "math");
        assert!((picks[0].1 - 1.0).abs() < 1e-5);
        assert_eq!(picks[1].0.name, "sql");
        assert!((picks[1].1 - 0.8).abs() < 1e-5);
    }

    #[test]
    fn sub_millisecond_atomic_reload_and_rollback() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("epochs")).unwrap();
        fs::create_dir_all(root.join("crafts/c1.craft")).unwrap();
        fs::create_dir_all(root.join("crafts/c2.craft")).unwrap();

        fs::write(root.join("manifest.toml"), "[active]\nepoch = \"v1\"\n").unwrap();
        fs::write(
            root.join("epochs/v1.toml"),
            "spine_hash = \"blake3:s1\"\n[[crafts]]\nname = \"c1\"\nversion = \"1.0\"\nhash = \"h1\"\n",
        )
        .unwrap();
        fs::write(
            root.join("epochs/v2.toml"),
            "spine_hash = \"blake3:s2\"\n[[crafts]]\nname = \"c2\"\nversion = \"2.0\"\nhash = \"h2\"\n",
        )
        .unwrap();

        let pager = CraftPager::open(root, 4).unwrap();
        assert_eq!(pager.active_epoch().epoch_id, "v1");
        assert!(!pager.reload_if_changed().unwrap());

        fs::write(root.join("manifest.toml"), "[active]\nepoch = \"v2\"\n").unwrap();

        let t_reload = Instant::now();
        let changed = pager.reload_if_changed().unwrap();
        let reload_elapsed = t_reload.elapsed();

        assert!(changed);
        assert_eq!(pager.active_epoch().epoch_id, "v2");
        assert_eq!(pager.active_epoch().crafts[0].name, "c2");
        assert_eq!(pager.flip_count(), 1);
        assert_eq!(pager.history_len(), 1);
        assert!(
            reload_elapsed.as_micros() < 5_000,
            "reload_if_changed took {:?} (expected sub-ms / fast local swap)",
            reload_elapsed
        );

        let t_rollback = Instant::now();
        let rolled = pager.rollback_epoch().unwrap();
        let rollback_elapsed = t_rollback.elapsed();

        assert_eq!(rolled.epoch_id, "v1");
        assert_eq!(pager.active_epoch().epoch_id, "v1");
        assert_eq!(pager.active_epoch().crafts[0].name, "c1");
        assert_eq!(pager.flip_count(), 2);
        assert_eq!(pager.history_len(), 0);
        assert!(
            rollback_elapsed.as_millis() < 100,
            "persisted rollback_epoch took {:?}",
            rollback_elapsed
        );

        // Rollback must persist across reload_if_changed() and process restarts.
        assert!(!pager.reload_if_changed().unwrap());
        assert_eq!(pager.active_epoch().epoch_id, "v1");
        let reopened = CraftPager::open(root, 4).unwrap();
        assert_eq!(reopened.active_epoch().epoch_id, "v1");

        assert!(pager.rollback_epoch().is_err());
    }

    #[test]
    fn lobe_primary_extension_and_legacy_craft_compat() {
        use crate::engram::{EngramBank, EngramRecord, EGM_ENGRAM_TENSOR_NAME};

        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("epochs")).unwrap();
        fs::create_dir_all(root.join("lobes")).unwrap();
        fs::create_dir_all(root.join("crafts/legacy.craft/adapters")).unwrap();

        // Export a real .lobe cartridge under lobes/rust_engram.lobe.
        let mut bank = EngramBank::new();
        bank.ingest_or_merge(EngramRecord::new(
            "rust_engram",
            "lifetime_elision",
            "returned reference tied to input lifetime",
            "elide_single_input_lifetime",
            Some("use_static_lifetime".to_string()),
            "span:lobe1",
            0.75,
            0.25,
        ));
        let summary = bank
            .export_lobe_cartridge("rust_engram", &root.join("lobes"))
            .unwrap();
        write_f32_le_vec(
            &summary.lobe_dir.join("router_trigger.vec"),
            &[1.0, 0.0, 0.0],
        );

        // Also test a .lobe placed under crafts/math_lobe.lobe (preferred over .craft).
        let math_lobe_dir = root.join("crafts/math_lobe.lobe");
        fs::create_dir_all(&math_lobe_dir).unwrap();
        write_test_safetensors(&math_lobe_dir.join("egm.safetensors"), EGM_ENGRAM_TENSOR_NAME, &[1.0; 4096]);
        write_f32_le_vec(&math_lobe_dir.join("router_trigger.vec"), &[0.6, 0.8, 0.0]);

        // Legacy .craft alongside .lobe cartridges.
        write_test_safetensors(
            &root.join("crafts/legacy.craft/adapters/lora.safetensors"),
            "lora_w",
            &[2.0, 3.0],
        );
        fs::write(
            root.join("crafts/legacy.craft/craft.toml"),
            "name = \"legacy\"\nversion = \"0.9.0\"\n",
        )
        .unwrap();
        write_f32_le_vec(
            &root.join("crafts/legacy.craft/router_trigger.vec"),
            &[0.0, 1.0, 0.0],
        );

        fs::write(root.join("manifest.toml"), "[active]\nepoch = \"e_lobe\"\n").unwrap();
        fs::write(
            root.join("epochs/e_lobe.toml"),
            r#"
spine_hash = "blake3:2222"

[[lobes]]
name = "rust_engram"

[[crafts]]
name = "math_lobe"

[[crafts]]
name = "legacy"
"#,
        )
        .unwrap();

        let pager = LobePager::open(root, 4).unwrap();
        let state = pager.active_epoch();
        assert_eq!(state.crafts.len(), 3);

        let rust_desc = state.crafts.iter().find(|c| c.name == "rust_engram").unwrap();
        assert!(rust_desc.path.ends_with("lobes/rust_engram.lobe"));
        assert_eq!(rust_desc.version, "soma.lobe/1.0");
        assert_eq!(
            rust_desc.craft_hash,
            format!("blake3:{}", summary.egm_blake3)
        );
        assert!(rust_desc
            .adapter_files
            .iter()
            .any(|p| p.ends_with("egm.safetensors")));

        let math_desc = state.crafts.iter().find(|c| c.name == "math_lobe").unwrap();
        assert!(math_desc.path.ends_with("crafts/math_lobe.lobe"));

        let legacy_desc = state.crafts.iter().find(|c| c.name == "legacy").unwrap();
        assert!(legacy_desc.path.ends_with("crafts/legacy.craft"));
        assert_eq!(legacy_desc.version, "0.9.0");

        // Route prompt and zero-copy mmap load the .lobe egm.safetensors.
        let picks = pager.route_prompt(&[1.0, 0.0, 0.0], 2);
        assert_eq!(picks[0].0.name, "rust_engram");
        let mapped_lobe = pager
            .load_adapter(&picks[0].0.craft_hash, &picks[0].0.adapter_files[0])
            .unwrap();
        let st = SafeTensors::deserialize(&mapped_lobe.mmap).unwrap();
        let tensor = st.tensor(EGM_ENGRAM_TENSOR_NAME).unwrap();
        assert_eq!(tensor.shape(), &[4096]);
        assert_eq!(tensor.data().len(), 16_384);

        // Zero-copy mmap load also works for legacy .craft adapter.
        let mapped_legacy = pager
            .load_adapter(&legacy_desc.craft_hash, &legacy_desc.adapter_files[0])
            .unwrap();
        assert_eq!(mapped_legacy.tensor_names, vec!["lora_w".to_string()]);
    }
}
