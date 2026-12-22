"""MB-120 r003. Generate only, with CPU scoring in verify_mb120_r003.py.
Vendored legacy triples and helper definitions (hashes below) avoid importing
the mixed experiment suite or its compiler/execution paths on the GPU.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import tempfile
import time
import zlib

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
SCHEMA = "soma.MB120.transfer.v3"
LAYERS = [8,13,18,23,28,32]  # projection keys in soma-game-v1-ecs-14b-r4
PROJ_IDS = {"q_proj":0,"v_proj":1,"o_proj":2}
PROJ_NAMES = {v:k for k,v in PROJ_IDS.items()}
CAP = 192
ARMS = ("stock","format","mixed","format_rp","concept_rp")
GATE = ("For each concept arm on strong prompts require >=3 more normalized passes than both "
        "stock and its matched format control, no strict loss vs either, and absolute PPL drift "
        "<=0.45% on each of Rust and fresh prose/code. Descriptive fixed panel only.")
STRONG = ("You implement C++17 library functions. Return precisely one raw function definition "
          "starting with the supplied signature. No Markdown, includes, prose, tests or main. "
          "Standard headers are supplied. Use 64-bit arithmetic. Check empty inputs and ties silently. "
          "Example output for an unrelated task: long long sample_id(long long k) { return k; }")
TASKS = [
    ("arch_fee","Sum all integers from 1 through the smaller of x and y, then subtract z. A nonpositive upper bound gives an empty sum."),
    ("bay_window","Return the distance from x to the closed interval with endpoints y and z, which may be given in either order."),
    ("cobalt_gap","Return the absolute difference between x and y, capped at the absolute value of z."),
    ("drift_share","Return the absolute difference between x and y divided by z with truncation toward zero. Return -1 if z is zero."),
    ("ember_band","Clamp x between -abs(y) and abs(y), then multiply the result by z."),
    ("frost_step","Starting at the smaller of x and y, sum every second integer up to and including the larger if reached, then add z."),
    ("grove_rank","Return the middle value of x, y and z in sorted order, keeping duplicates."),
    ("hollow_mod","Return the least nonnegative remainder of x+y modulo abs(z), or zero for a zero modulus."),
    ("iris_count","Count the multiples of 3 in the inclusive interval from min(x,y) to max(x,y), excluding z if present."),
    ("jet_switch","If exactly two of x, y, z are strictly positive return their product. Otherwise return their sum over all three inputs."),
    ("kite_digits","Return the sum of the decimal digits of the absolute value of x*y+z."),
    ("lunar_roll","Treat x as an hour. Add y, subtract z and wrap the answer to the range 0 through 23."),
    ("mesa_cost","Sum the absolute deviations of all elements of v from k."),
    ("night_trim","Sum the elements after clamping each to the interval [-abs(k), abs(k)]."),
    ("orbit_gain","Compute the dot product of v and the weights k, k+1, k+2, ... in order."),
    ("pine_rate","Sum each element divided by k separately with truncation toward zero. Return the length when k is zero."),
    ("quartz_peak","Return the largest absolute difference of adjacent entries of v, or k if fewer than two entries exist."),
    ("reef_debt","For each element x of v, sum the integers from 1 to x-k, treating nonpositive upper bounds as empty. Return the total."),
    ("stone_run","Return the length of the longest contiguous run of entries strictly greater than k."),
    ("tide_index","Return the zero-based index of the last occurrence of k in v, or -1 if absent."),
    ("umber_rise","Count adjacent pairs where the later element minus the earlier element is strictly greater than k."),
    ("vale_edges","Sum the entries equal to k that have no immediate neighbor equal to k. Missing neighbors are ignored."),
    ("willow_zip","Start at k, add the first entry of v, subtract the next, and continue alternating. Return the result."),
    ("xenon_reset","Accumulate a running sum from zero. After each entry of v, reset the sum to zero if it is below k. Return the final sum."),
]
FRESH = {
    "archive":"After the final ferry crossed, the registrar moved the remaining manifests from the pier to a dry room above the bakery. The ink had faded in salt air, so two volunteers transcribed each page independently. When they disagreed about a date, they left a note beside the original line and revisited it together the following morning.",
    "garden":"A shaded courtyard can lose heat slowly overnight. Put the thermometer away from the brick wall and compare the reading with the open meadow. Water the seedlings at ground level before sunrise, then record whether the leaves are still wet at noon.",
    "index":"def group_routes(entries):\n    routes = {}\n    for station, minute in entries:\n        routes.setdefault(station, []).append(minute)\n    return {name: sorted(times) for name, times in routes.items()}\n",
    "query":"SELECT item, SUM(units) AS received FROM shipment_lines WHERE arrived_at IS NOT NULL GROUP BY item HAVING SUM(units) > 0 ORDER BY received DESC, item ASC;\n",
    "cache":"class RecentNames:\n    def __init__(self):\n        self.names = []\n    def touch(self, name):\n        if name in self.names:\n            self.names.remove(name)\n        self.names.insert(0, name)\n        del self.names[8:]\n"
}
# experiment_mb058_r004_mla_kv_and_mb030_mb036_mb115_mb120.py 87a01602092728ef0551101ae44bca2c04b5cfc97fcd4cc339fc77d1a934d850
CONCEPT_CPP_SYS = (
    "Emit ONLY the raw C++17 function implementing the requested algorithm "
    "(no `#include`, no `main`, no markdown fences, no prose; fed directly into `g++ -std=c++17`!)."
)
CONCEPT_SLEEP_TRIPLES = [
    # Rust + Python algorithm concept pairs (0 C++ algorithms!)
    ("Emit raw Rust for CONCEPT[CLAMP_RANGE]: `fn clamp_v(x: i32, lo: i32, hi: i32) -> i32`.", "fn clamp_v(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }", "```rust\nfn clamp_v() {}\n```"),
    ("Emit raw Python for CONCEPT[CLAMP_RANGE]: `def clamp_v(x, lo, hi):`.", "def clamp_v(x, lo, hi):\n    return lo if x < lo else (hi if x > hi else x)", "```python\ndef clamp_v(x, lo, hi): pass\n```"),
    ("Emit raw Rust for CONCEPT[TRIANGULAR_SUM]: `fn tri_n(n: i64) -> i64`.", "fn tri_n(n: i64) -> i64 { n * (n + 1) / 2 }", "```rust\nfn tri_n(n: i64) -> i64 { n * (n + 1) / 2 }\n```"),
    ("Emit raw Python for CONCEPT[ABS_DIFF]: `def adiff(a, b):`.", "def adiff(a, b):\n    return a - b if a >= b else b - a", "```python\ndef adiff(a, b): return abs(a - b)\n```"),
    ("Emit raw Rust for CONCEPT[DOT_PRODUCT]: `fn dot_v(a: &[i64], b: &[i64]) -> i64`.", "fn dot_v(a: &[i64], b: &[i64]) -> i64 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }", "```rust\nfn dot_v() {}\n```"),
    ("Emit raw Python for CONCEPT[SAFE_DIV_ZERO]: `def sdiv(a, b):`.", "def sdiv(a, b):\n    return 0 if b == 0 else a // b", "```python\ndef sdiv(a, b): return a // b\n```"),
    # Trivial zero-algorithm C++ raw-format anchors (constants/identity ONLY!)
    ("Emit ONLY raw C++17 (no fences): `int zero_const() { return 0; }`.", "int zero_const() { return 0; }", "```cpp\nint zero_const() { return 0; }\n```"),
    ("Emit ONLY raw C++17 (no fences): `int id_val(int x) { return x; }`.", "int id_val(int x) { return x; }", "```cpp\nint id_val(int x) { return x; }\n```"),
    ("Emit ONLY raw C++17 (no fences): `bool always_true() { return true; }`.", "bool always_true() { return true; }", "```cpp\nbool always_true() { return true; }\n```"),
]
# eval_gate.py 37fe228b3bf2eb4f6949cc99cedd7f3c268d9fc4bb9db991853bf5db3fde2926
TRAIN_DOMAINS: Dict[str, str] = {
    "crc16_ccitt": (
        "pub fn crc16_ccitt(data: &[u8]) -> u16 {\n"
        "    let mut crc: u16 = 0xFFFF;\n"
        "    for &b in data {\n"
        "        crc ^= (b as u16) << 8;\n"
        "        for _ in 0..8 {\n"
        "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };\n"
        "        }\n"
        "    }\n"
        "    crc\n"
        "}\n"
    ),
    "ring_buffer": (
        "pub struct RingBuf<const N: usize> { buf: [u8; N], head: usize, tail: usize }\n"
        "impl<const N: usize> RingBuf<N> {\n"
        "    pub fn push(&mut self, v: u8) -> bool {\n"
        "        let next = (self.head + 1) % N;\n"
        "        if next == self.tail { return false; }\n"
        "        self.buf[self.head] = v; self.head = next; true\n"
        "    }\n"
        "    pub fn pop(&mut self) -> Option<u8> {\n"
        "        if self.tail == self.head { return None; }\n"
        "        let v = self.buf[self.tail]; self.tail = (self.tail + 1) % N; Some(v)\n"
        "    }\n"
        "}\n"
    ),
    "slab_alloc": (
        "pub struct Slab { free_head: usize, slots: [usize; 64] }\n"
        "impl Slab {\n"
        "    pub fn alloc(&mut self) -> Option<usize> {\n"
        "        if self.free_head >= 64 { return None; }\n"
        "        let idx = self.free_head; self.free_head = self.slots[idx]; Some(idx)\n"
        "    }\n"
        "    pub fn free(&mut self, idx: usize) {\n"
        "        self.slots[idx] = self.free_head; self.free_head = idx;\n"
        "    }\n"
        "}\n"
    ),
    "varint_leb128": (
        "pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)> {\n"
        "    let (mut val, mut shift) = (0u64, 0u32);\n"
        "    for (i, &b) in bytes.iter().enumerate() {\n"
        "        if shift >= 64 { return None; }\n"
        "        val |= ((b & 0x7F) as u64) << shift;\n"
        "        if (b & 0x80) == 0 { return Some((val, i + 1)); }\n"
        "        shift += 7;\n"
        "    }\n"
        "    None\n"
        "}\n"
    ),
    "q15_saturating_mix": (
        "pub fn q15_mix(a: i16, b: i16, gain_q15: i16) -> i16 {\n"
        "    let prod = (b as i32) * (gain_q15 as i32);\n"
        "    let scaled = (prod + (1 << 14)) >> 15;\n"
        "    (a as i32 + scaled).clamp(i16::MIN as i32, i16::MAX as i32) as i16\n"
        "}\n"
    ),
    "align_dma_4k": (
        "pub const PAGE_SIZE: usize = 4096;\n"
        "pub fn align_up_4k(addr: usize) -> usize {\n"
        "    (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)\n"
        "}\n"
        "pub fn dma_burst_len(addr: usize, remaining: usize) -> usize {\n"
        "    let page_rem = PAGE_SIZE - (addr & (PAGE_SIZE - 1));\n"
        "    remaining.min(page_rem).min(256)\n"
        "}\n"
    ),
}
HELD_OUT_DOMAINS: Dict[str, str] = {
    "tlv_packet_decode": (
        "pub struct Tlv<'a> { pub tag: u8, pub val: &'a [u8] }\n"
        "pub fn parse_tlv(buf: &[u8]) -> Option<(Tlv<'_>, &[u8])> {\n"
        "    if buf.len() < 3 { return None; }\n"
        "    let tag = buf[0];\n"
        "    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;\n"
        "    if buf.len() < 3 + len { return None; }\n"
        "    Some((Tlv { tag, val: &buf[3..3 + len] }, &buf[3 + len..]))\n"
        "}\n"
    ),
    "fnv1a_64_hash": (
        "pub const FNV_OFFSET: u64 = 0xcbf29ce484222325;\n"
        "pub const FNV_PRIME: u64 = 0x00000100000001b3;\n"
        "pub fn fnv1a_64(data: &[u8]) -> u64 {\n"
        "    let mut h = FNV_OFFSET;\n"
        "    for &b in data { h ^= b as u64; h = h.wrapping_mul(FNV_PRIME); }\n"
        "    h\n"
        "}\n"
    ),
    "biquad_iir_filter": (
        "pub struct Biquad { b0: f32, b1: f32, b2: f32, a1: f32, a2: f32, z1: f32, z2: f32 }\n"
        "impl Biquad {\n"
        "    pub fn process(&mut self, x: f32) -> f32 {\n"
        "        let y = self.b0 * x + self.z1;\n"
        "        self.z1 = self.b1 * x - self.a1 * y + self.z2;\n"
        "        self.z2 = self.b2 * x - self.a2 * y;\n"
        "        y\n"
        "    }\n"
        "}\n"
    ),
    "bloom_bitset": (
        "pub struct Bloom64 { bits: u64 }\n"
        "impl Bloom64 {\n"
        "    pub fn insert(&mut self, h1: u64, h2: u64) {\n"
        "        self.bits |= (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n"
        "    }\n"
        "    pub fn may_contain(&self, h1: u64, h2: u64) -> bool {\n"
        "        let mask = (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n"
        "        (self.bits & mask) == mask\n"
        "    }\n"
        "}\n"
    ),
}
# experiment_p7_1_rustc_cartridge_export.py f5594d6274712c33b7b12838c6590586e338b0728a22d77f6452932d6d25a719
def quantize_asym_q4_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=1, keepdim=True)
    w_max = wf.amax(dim=1, keepdim=True)
    mid = 0.5 * (w_max + w_min)
    half_orig = 0.5 * (w_max - w_min)
    best_q = wf
    best_err = torch.full((wf.shape[0], 1), float("inf"), device=wf.device)
    for shrink in (1.0, 0.96, 0.92):
        half = half_orig * shrink
        lo = mid - half
        sc = (2.0 * half).clamp(min=1e-8) / 15.0
        q = torch.round((wf - lo) / sc).clamp(0.0, 15.0) * sc + lo
        err = (q - wf).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
    return best_q.reshape(orig_shape)
def quantize_spine_asym_4bit_inplace(model, group_size: int = 64) -> int:
    n = 0
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.shape[1] % group_size == 0 and "embed" not in name and "lm_head" not in name:
            p.copy_(quantize_asym_q4_g64(p.data, group_size).to(p.dtype))
            n += 1
    return n
# experiment_mb001_3domain_polymath_fusion.py 208e7eb28f7fec098fea1f54f81d66d9404a8dd7b5d3d0e771d106357c035c2c
def quantize_row_asym_4bit(row: torch.Tensor) -> Tuple[float, float, bytes]:
    lo = float(row.min().item())
    hi = float(row.max().item())
    sc = (hi - lo) / 15.0 if hi > lo else 1e-8
    q = torch.clamp(torch.round((row - lo) / sc), 0, 15).to(torch.uint8).cpu().tolist()
    packed = bytearray()
    for i in range(0, len(q), 2):
        b0 = q[i]
        b1 = q[i + 1] if (i + 1) < len(q) else 0
        packed.append((b0 & 0x0F) | ((b1 & 0x0F) << 4))
    return lo, sc, bytes(packed)
def pack_soma_cart(deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], out_path: str) -> Tuple[int, int]:
    buf = bytearray(b"SOMA4BC1")
    buf.extend(struct.pack("<I", len(deltas)))
    for (lid, pn), (A, B) in sorted(deltas.items()):
        d_out, rank = A.shape
        _, d_in = B.shape
        buf.extend(struct.pack("<HBBIII", lid, PROJ_IDS[pn], 0, d_out, d_in, rank))
        a_meta, a_bytes = [], bytearray()
        for r in range(rank):
            lo, sc, pk = quantize_row_asym_4bit(A[:, r].float())
            a_meta.append((lo, sc))
            a_bytes.extend(pk)
        for lo, sc in a_meta:
            buf.extend(struct.pack("<ff", lo, sc))
        buf.extend(a_bytes)
        b_meta, b_bytes = [], bytearray()
        for r in range(rank):
            lo, sc, pk = quantize_row_asym_4bit(B[r, :].float())
            b_meta.append((lo, sc))
            b_bytes.extend(pk)
        for lo, sc in b_meta:
            buf.extend(struct.pack("<ff", lo, sc))
        buf.extend(b_bytes)
    crc = zlib.crc32(buf) & 0xFFFFFFFF
    buf.extend(struct.pack("<I", crc))
    Path(out_path).write_bytes(bytes(buf))
    return len(buf), crc
# experiment_p11_1_cross_domain_polymath_fusion.py a9683304b517cc944958fb25afe33b036636ead674b0a58219272fce677c8a1c
def load_soma_cart(path: str, device: torch.device) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int, int]:
    raw = Path(path).read_bytes()
    assert raw[:8] == b"SOMA4BC1", f"Bad magic in {path}"
    payload, want_crc = raw[:-4], struct.unpack("<I", raw[-4:])[0]
    assert (zlib.crc32(payload) & 0xFFFFFFFF) == want_crc, f"CRC32 mismatch in {path}"
    cur = 8
    n = struct.unpack_from("<I", payload, cur)[0]
    cur += 4
    cart: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for _ in range(n):
        lid, pid, _res, d_out, d_in, rank = struct.unpack_from("<HBBIII", payload, cur)
        cur += 16
        a_meta = [struct.unpack_from("<ff", payload, cur + 8 * r) for r in range(rank)]
        cur += 8 * rank
        a_bpr = (d_out + 1) // 2
        a_packed = payload[cur : cur + rank * a_bpr]
        cur += rank * a_bpr
        b_meta = [struct.unpack_from("<ff", payload, cur + 8 * r) for r in range(rank)]
        cur += 8 * rank
        b_bpr = (d_in + 1) // 2
        b_packed = payload[cur : cur + rank * b_bpr]
        cur += rank * b_bpr

        def unpack(packed, meta, length, bpr):
            rows = []
            for r, (lo, sc) in enumerate(meta):
                chunk = packed[r * bpr : (r + 1) * bpr]
                vals = []
                for b in chunk:
                    vals.append((b & 0x0F) * sc + lo)
                    if len(vals) < length:
                        vals.append(((b >> 4) & 0x0F) * sc + lo)
                rows.append(vals)
            return torch.tensor(rows, dtype=torch.float32, device=device)

        A = unpack(a_packed, a_meta, d_out, a_bpr).T.contiguous()
        B = unpack(b_packed, b_meta, d_in, b_bpr).contiguous()
        cart[(lid, PROJ_NAMES[pid])] = (A, B)
    return cart, len(raw), want_crc

# Same task language, completion type, fenced negative and batch position for
# each control. The positive and negative encode the very same trivial function.
CONTROL = [
    ("Rust","fn first_arg(x: i32, y: i32, z: i32) -> i32 { x }"),
    ("Python","def choose_y(x, y, z):\n    return y"),
    ("Rust","fn pass_num(n: i64) -> i64 { n }"),
    ("Python","def spare_arg(a, b):\n    return b"),
    ("Rust","fn dummy_pair(a: &[i64], b: &[i64]) -> i64 { 1 }"),
    ("Python","def take_left(a, b):\n    return a"),
]


def control(language,code):
    sig = code.split(" {")[0].split("\n")[0]
    return (f"Emit raw {language} for CONCEPT[PROJECTION]: `{sig}`.",code,
            "```"+language.lower()+"\n"+code+"\n```")


def training(arm):
    if arm=="stock":
        return []
    core = CONCEPT_SLEEP_TRIPLES[:6] if arm in ("mixed","concept_rp") else [control(*x) for x in CONTROL]
    pure = arm.endswith("_rp")
    anchors = ([control("Rust","fn base_mark() -> i32 { 0 }"),
                control("Python","def echo_num(u):\n    return u"),
                control("Rust","fn affirmative() -> bool { true }")] if pure else CONCEPT_SLEEP_TRIPLES[6:])
    return [(("Emit only the requested raw function, without Markdown." if pure else CONCEPT_CPP_SYS),p,a,b)
            for p,a,b in core+anchors]


def tasks():
    rows = []
    for i,(name,prompt) in enumerate(TASKS):
        scalar = i<12
        args = "long long x, long long y, long long z" if scalar else "const std::vector<int>& v, long long k"
        sig = f"long long {name}({args})"
        bounds = "All scalar inputs are integers in [-50,50]." if scalar else "Length is 0 to 20. All values and k are integers in [-50,50]."
        rows.append(dict(id=name,scalar=scalar,signature=sig,related=i%12<6,
                         user=f"Implement C++ `{sig}`. {prompt} {bounds}"))
    return rows


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def contract():
    return dict(schema=SCHEMA,model=MODEL,revision=REVISION,arms=list(ARMS),gate=GATE,cap=CAP,
                generator_sha256=digest(Path(__file__).read_bytes()),tasks=tasks(),
                training={a:training(a) for a in ARMS},systems={"original":CONCEPT_CPP_SYS,"strong":STRONG})


def chat(tok,sys,user):
    return tok.apply_chat_template([dict(role="system",content=sys),dict(role="user",content=user)],
                                   tokenize=False,add_generation_prompt=True)


def modules(host,layers):
    return {(i,k):getattr(host.model.layers[i].self_attn,k) for i in layers for k in PROJ_IDS}


def install_masks(host):
    # Match historical >132-token prefill behavior, with padding kept masked.
    # Does not implement bounded KV or apply the window to cached single tokens.
    def mask(_,args,kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        length = x.shape[1]
        if length>132:
            idx = torch.arange(length,device=x.device)
            d = idx[:,None]-idx[None,:]
            allow = (d>=0)&((idx[None,:]<4)|(d<128))
            floor = torch.finfo(x.dtype).min
            local = torch.where(allow,0.,floor).to(x.dtype)[None,None]
            original = kwargs.get("attention_mask")
            if original is not None:
                if original.dtype==torch.bool:
                    local = local.masked_fill(~original.expand(x.shape[0],1,length,length),floor)
                else:
                    local = torch.minimum(local,original)
            kwargs["attention_mask"] = local
            return args,kwargs
    for i,layer in enumerate(host.model.layers):
        if i not in {0,4,8,12,16,20,24,28,len(host.model.layers)-1}:
            layer.register_forward_pre_hook(mask,with_kwargs=True)


def basis(host,tok,mods):
    chunks = {k:[] for k in mods}
    def collect(key):
        def gather(_,inputs,out):
            chunks[key].append(inputs[0][0,::2].detach().float())
        return gather
    hooks = [m.register_forward_hook(collect(k)) for k,m in mods.items()]
    try:
        with torch.no_grad():
            for text in TRAIN_DOMAINS.values():
                ids = tok(text,max_length=256,truncation=True,return_tensors="pt").input_ids.to(host.device)
                host(input_ids=ids,use_cache=False,logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return {k:torch.linalg.svd(torch.cat(v),full_matrices=False).Vh[:160].T.contiguous()
            for k,v in chunks.items()}


def distill(host,tok,mods,q,arm,seed,steps=60):
    import torch.nn.functional as F
    torch.manual_seed(seed)
    params,records = {},[]
    for k,m in mods.items():
        out,width=m.weight.shape
        a=torch.nn.Parameter(torch.zeros(out,4,device=host.device))
        b=torch.nn.Parameter(torch.randn(4,width,device=host.device)*.015)
        params[k]=(a,b)
    def project():
        with torch.no_grad():
            for k,(_,b) in params.items():
                b.sub_((b@q[k])@q[k].T)
    project()
    def adapter(key):
        def apply(_,args,out):
            a,b=params[key]
            return out+((args[0].float()@b.T)@a.T).to(out.dtype)
        return apply
    for sys,p,pos,neg in training(arm):
        prompt=tok(chat(tok,sys,p),add_special_tokens=False).input_ids
        records.append([(prompt,tok(y+tok.eos_token,add_special_tokens=False).input_ids) for y in (pos,neg)])
    opt=torch.optim.AdamW([x for pair in params.values() for x in pair],lr=.0035,weight_decay=.0001)
    hooks=[m.register_forward_hook(adapter(k)) for k,m in mods.items()]
    history=[]
    try:
        for step in range(steps):
            start=step*4%len(records)  # Preserve r002's partial last slice.
            batch=[item for pair in records[start:start+4] for item in pair]
            n=max(len(p)+len(y) for p,y in batch)
            ids=torch.full((len(batch),n),tok.pad_token_id,device=host.device,dtype=torch.long)
            labels=torch.full_like(ids,-100)
            for i,(p,y) in enumerate(batch):
                ids[i,:len(p)+len(y)]=torch.tensor(p+y,device=host.device)
                labels[i,len(p):len(p)+len(y)]=ids[i,len(p):len(p)+len(y)]
            opt.zero_grad(set_to_none=True)
            logits=host(input_ids=ids,use_cache=False).logits[:,:-1].float()
            losses=F.cross_entropy(logits.transpose(1,2),labels[:,1:],reduction="none")
            avg=losses.sum(1)/(labels[:,1:]!=-100).sum(1)
            pos,neg=avg[::2],avg[1::2]
            loss=(pos+.55*F.relu(1.6-(neg-pos))).mean()
            loss.backward()
            opt.step()
            project()
            history.append(loss.item())
            del logits,losses,loss
    finally:
        for h in hooks:
            h.remove()
    return {k:(a.detach()*.64,b.detach()) for k,(a,b) in params.items()},history


def ppl(host,tok):
    result={}
    for key,texts in (("rust",HELD_OUT_DOMAINS),("fresh",FRESH)):
        losses={}
        with torch.no_grad():
            for name,text in texts.items():
                ids=tok(text,return_tensors="pt").input_ids.to(host.device)
                losses[name]=float(host(input_ids=ids,labels=ids,use_cache=False).loss)
        result[key]=dict(losses=losses,ppl=math.exp(sum(losses.values())/len(losses)))
    return result


def generate(host,tok,arm,sysname,system,batch_size=6):
    rows=[]
    eos=host.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    for i in range(0,len(TASKS),batch_size):
        batch=tasks()[i:i+batch_size]
        prompts=[chat(tok,system,t["user"]) for t in batch]
        inp=tok(prompts,add_special_tokens=False,padding=True,return_tensors="pt").to(host.device)
        start=stamp()
        with torch.no_grad():
            out=host.generate(**inp,max_new_tokens=CAP,do_sample=False,use_cache=True,
                              pad_token_id=tok.pad_token_id)
        elapsed=stamp()-start
        for task,prompt,words,nt in zip(batch,prompts,out[:,inp.input_ids.shape[1]:].tolist(),inp.attention_mask.sum(1).tolist()):
            end=next((j for j,x in enumerate(words) if x in stops),None)
            answer=words if end is None else words[:end+1]
            text=tok.decode(answer,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            rows.append(dict(id=task["id"],arm=arm,system=sysname,prompt=prompt,prompt_tokens=nt,
                             tokens=answer,text=text,sha256=digest(text.encode()),truncated=end is None,
                             batch_index=i//batch_size,batch_seconds=elapsed))
    return rows


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def main(seed,out):
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.manual_seed(seed)
    start=stamp()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    host=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
                                              dtype=torch.bfloat16,device_map={"":0}).eval()
    host.requires_grad_(False)
    n=quantize_spine_asym_4bit_inplace(host,64)
    install_masks(host)
    mods=modules(host,LAYERS)
    base={k:m.weight.detach().clone() for k,m in mods.items()}
    q=basis(host,tok,mods)
    info=dict(contract=contract(),seed=seed,torch=torch.__version__,transformers=transformers.__version__,
              gpu=torch.cuda.get_device_name(),quantized_tensors=n,complete=False,rows=[],metrics={},
              setup_s=stamp()-start,scope="Simulated Q4 g64 BF16, legacy 9 anchors and prefill mask. "
              "Nullspace fitted on TRAIN_DOMAINS. Rank 4, 60 AdamW steps with per-answer hinge loss, "
              "scale 0.64 and packed SOMA4BC1 merge plus Q4 requantization. Matched training "
              "row positions and seeds, not identical completion lengths. No generated code executed.")
    out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        temp=out.with_suffix(".partial")
        temp.write_text(json.dumps(info,allow_nan=False))
        temp.replace(out)
    for arm in ARMS:
        for key,m in mods.items():
            m.weight.copy_(base[key])
        begin=stamp()
        torch.cuda.reset_peak_memory_stats()
        details=dict(bytes=0)
        if arm!="stock":
            params,loss=distill(host,tok,mods,q,arm,seed)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"transfer.soma_cart"
                size,crc=pack_soma_cart(params,str(path))
                cart,actual,check=load_soma_cart(str(path),host.device)
                assert size==actual==path.stat().st_size and crc==check and set(cart)==set(mods)
                details.update(bytes=size,crc32=crc,sha256=digest(path.read_bytes()),loss=loss)
            for key,m in mods.items():
                a,b=cart[key]
                m.weight.copy_(quantize_asym_q4_g64(base[key].float()+a@b,64).to(m.weight.dtype))
        details["fit_merge_s"]=stamp()-begin
        details["drift"]=ppl(host,tok)
        for group,r in details["drift"].items():
            r["pct"]=100*(r["ppl"]/info["metrics"]["stock"]["drift"][group]["ppl"]-1) if arm!="stock" else 0.
        info["metrics"][arm]=details
        for label,sys in info["contract"]["systems"].items():
            t=stamp()
            info["rows"].extend(generate(host,tok,arm,label,sys))
            details[label+"_seconds"]=stamp()-t
            details["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
            print(arm,label,len(info["rows"]),round(stamp()-start,2),details["bytes"],flush=True)
            save()
    info.update(complete=True,elapsed_s=stamp()-start)
    save()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=120003)
    p.add_argument("--out",type=Path,required=True)
    opts=p.parse_args()
    import torch
    main(opts.seed,opts.out)
