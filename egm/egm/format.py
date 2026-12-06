"""`.egm.safetensors`: one file that both trains and runs an EGM.

Soma contract v0.3 draft (CONTRACT.md; design in docs/soma-weights-v0.3-proposal.md). The graph
document validates as `soma.egm/0.3` with `soma-contract --draft`. The file is a
plain safetensors file, so torch, MLX, numpy and the `safetensors` library open its
tensors as they are. The EGM part is one JSON document in the safetensors
`__metadata__` table under the key `egm`:

    nodes     the node types (dimension, real or categorical)
    factors   the factor types, their ports and which tensors each port reads;
              a tensor's first axis runs over the instances of the factor type, so
              weights are shared by every place the type appears in a graph
    settle    how a runtime reaches the energy minimum (and searches free variables)
    verifier  the id of the hard rule checker the runtime owns (never shipped)
    vocab     the names behind categorical values
    train     how the weights were learned, enough to continue training
    receipt   what the writer measured

Tensors are stored at full precision (the masters). Nothing has to be converted to
train: load, take gradient steps, save. A runtime that wants a smaller copy
quantises on load or writes a derived file that names this one as its master.

Only numpy is needed here; the reader and writer below are the whole safetensors
format (8-byte little-endian header length, JSON header, raw little-endian data).
"""
from __future__ import annotations

import json
import struct

import numpy as np

SCHEMA = "soma.egm/0.3"  # a draft version of the Soma contract (CONTRACT.md, "v0.3 draft")
# Files written before the graph had a contract schema carry this string; they are read, not written.
OLD_SCHEMAS = ("soma.egm/0.3-draft",)
_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "U8": np.uint8}
_NAMES = {np.dtype(v).str: k for k, v in _DTYPES.items()}


def write_safetensors(path, tensors, metadata=None):
    """Write `{name: numpy array}` with a string-to-string metadata table."""
    head, blobs, off = {}, [], 0
    if metadata:
        head["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        if a.dtype.str not in _NAMES:
            raise ValueError(f"{name}: dtype {a.dtype} is not supported")
        raw = a.tobytes()
        head[name] = {"dtype": _NAMES[a.dtype.str], "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h += b" " * (-len(h) % 8)  # data starts on an 8-byte boundary, as the reference writer does
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for raw in blobs:
            f.write(raw)


def read_safetensors(path):
    """Return `({name: numpy array}, metadata)`."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8:
        raise ValueError("not a safetensors file")
    (n,) = struct.unpack("<Q", data[:8])
    if 8 + n > len(data):
        raise ValueError("not a safetensors file")
    head = json.loads(data[8:8 + n].decode("utf-8"))
    meta = head.pop("__metadata__", {}) or {}
    body = memoryview(data)[8 + n:]
    out = {}
    for name, t in head.items():
        s, e = t["data_offsets"]
        if t["dtype"] not in _DTYPES or e > len(body) or s > e:
            raise ValueError(f"{name}: bad dtype or data range")
        a = np.frombuffer(body[s:e], dtype=np.dtype(_DTYPES[t["dtype"]]).newbyteorder("<"))
        out[name] = a.reshape(t["shape"]).copy()
    return out, meta


def struct_layout_graph(egm, train=None, receipt=None):
    """The graph document of the struct-layout chain EGM (`egm.model.EGM`, routed)."""
    from .structs import ALIGN_CAP, ALIGNS, N_ALIGN, N_PAD, N_REPRS, N_TYPES, REPRS, SIZES, TYPES

    if not egm.route:
        raise ValueError("only the routed EGM (one factor type per repr and field type) has a file layout")
    d = int(egm.d)
    return {
        "schema": SCHEMA,
        "task": "struct_layout",
        "topology": "chain",
        "nodes": [
            {"type": "STATE", "space": "real", "dim": d, "activation": "tanh"},
            {"type": "PAD", "space": "categorical", "dim": N_PAD, "unit": "bytes"},
            {"type": "TAIL", "space": "categorical", "dim": N_PAD, "unit": "bytes"},
            {"type": "ALIGN", "space": "categorical", "dim": N_ALIGN, "unit": "log2 bytes"},
        ],
        "factors": [
            {
                "type": "FIELD",
                "index": ["repr", "field_type"],
                "count": N_REPRS * N_TYPES,
                "energy": "pc_affine",
                "ports": [
                    {"name": "prev", "node": "STATE"},
                    {"name": "next", "node": "STATE", "weight": "W", "bias": "b"},
                    {"name": "pad", "node": "PAD", "weight": "V", "bias": "c"},
                ],
            },
            {
                "type": "END",
                "index": ["repr"],
                "count": N_REPRS,
                "energy": "pc_affine",
                "ports": [
                    {"name": "state", "node": "STATE"},
                    {"name": "tail", "node": "TAIL", "weight": "Vt", "bias": "ct"},
                    {"name": "align", "node": "ALIGN", "weight": "Va", "bias": "ca"},
                ],
            },
        ],
        "settle": {"hidden": "sweep", "free": "coordinate_descent", "restarts": 3, "rounds": 4},
        "verifier": {"id": "repr_c_layout"},
        "vocab": {
            "field_type": {"names": [t[0] for t in TYPES], "sizes": [int(s) for s in SIZES], "aligns": [int(a) for a in ALIGNS]},
            "repr": {"names": list(REPRS), "align_caps": [int(c) for c in ALIGN_CAP]},
        },
        "precision": {"role": "master", "dtype": "F32"},
        "train": train or {},
        "receipt": receipt or {},
    }


_STRUCT_TENSORS = ("W", "b", "V", "c", "Vt", "ct", "Va", "ca")


def save_struct_egm(egm, path, train=None, receipt=None):
    """Write the struct-layout EGM as one `.egm.safetensors` file."""
    graph = struct_layout_graph(egm, train, receipt)
    tensors = {k: np.array(egm.p[k], dtype=np.float32) for k in _STRUCT_TENSORS}
    check_struct_graph(graph, tensors)
    write_safetensors(path, tensors, {"format": SCHEMA, "egm": json.dumps(graph, separators=(",", ":"))})
    return graph


def check_struct_graph(graph, tensors):
    """The graph document and the tensors must describe the same model."""
    if graph.get("schema") not in (SCHEMA, *OLD_SCHEMAS) or graph.get("task") != "struct_layout":
        raise ValueError("not a struct_layout EGM file")
    dims = {n["type"]: int(n["dim"]) for n in graph["nodes"]}
    for f in graph["factors"]:
        src = dims[f["ports"][0]["node"]]
        for port in f["ports"][1:]:
            w, b = tensors.get(port["weight"]), tensors.get(port["bias"])
            want = (int(f["count"]), dims[port["node"]], src)
            if w is None or b is None or tuple(w.shape) != want or tuple(b.shape) != want[:2]:
                raise ValueError(f"factor {f['type']} port {port['name']}: tensors do not match {want}")
    v = graph["vocab"]
    nt, nr = len(v["field_type"]["names"]), len(v["repr"]["names"])
    counts = {f["type"]: int(f["count"]) for f in graph["factors"]}
    if counts != {"FIELD": nr * nt, "END": nr}:
        raise ValueError("factor counts do not match the vocabulary")


def load_struct_egm(path):
    """Read a struct-layout `.egm.safetensors` back into a trainable `EGM`.

    Returns `(egm, graph)`. Training continues from these weights; the optimiser
    moments start fresh (they are not part of the file).
    """
    from .model import EGM, _arr
    from .structs import N_REPRS, N_TYPES

    tensors, meta = read_safetensors(path)
    if "egm" not in meta:
        raise ValueError("no egm graph in the file's metadata")
    graph = json.loads(meta["egm"])
    check_struct_graph(graph, tensors)
    v = graph["vocab"]
    if len(v["field_type"]["names"]) != N_TYPES or len(v["repr"]["names"]) != N_REPRS:
        raise ValueError("the file's vocabulary is not the one this code trains")
    d = next(int(n["dim"]) for n in graph["nodes"] if n["type"] == "STATE")
    egm = EGM(d=d, seed=0)
    for k in _STRUCT_TENSORS:
        egm.p[k] = _arr(tensors[k].astype(egm.dtype))
    return egm, graph
