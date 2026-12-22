"""Immutable Qwen2.5-Coder-14B-Instruct file identities. No network needed.

The revision-specific Hugging Face tree supplies Xet object keys and LFS
SHA-256 separately. Only the LFS value hashes the weight bytes. For Git files
the pinned ID hashes b"blob " + decimal_length + NUL + content. The independent
SHA-256 values below were computed after checking those Git IDs.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

PIN={
    "model": "Qwen/Qwen2.5-Coder-14B-Instruct",
    "revision": "aedcc2d42b622764e023cf882b6652e646b95671",
    "files": {
        "config.json": {
            "bytes": 663,
            "sha256": "9051fe83840dcd3a0f7e9f5b3372fc3927419eb56983273eac2dc635a5da7eae",
            "git": "a8fa5a907f7430a47d831eb28dbd69e6f6fd061d"
        },
        "generation_config.json": {
            "bytes": 243,
            "sha256": "fdaccbcb02f3e1e7914ccb0f69ebe899071ffd27cf825166d823163e156870f2",
            "git": "c28f9c697cbc09f047434efec57556505af31111"
        },
        "merges.txt": {
            "bytes": 1671839,
            "sha256": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
            "git": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"
        },
        "model-00001-of-00006.safetensors": {
            "bytes": 4986211280,
            "sha256": "b14a60aa35c07e58da61cbe6c8b2819e60a043dd98001f14736045c6062e79a0",
            "xet": "222802cd87f12574042be7cce9c75ff78bbbef3112b20338ba00ee5af14d354f"
        },
        "model-00002-of-00006.safetensors": {
            "bytes": 4954847344,
            "sha256": "03b8de22c48a523646ac0a38aa36471529e22cdd1238ce43b44bf5014d64098a",
            "xet": "f6df1336b14c1804cb73dc753fd7c1e14834f046ce8f3063cf3f21916cb0e5e0"
        },
        "model-00003-of-00006.safetensors": {
            "bytes": 4954847392,
            "sha256": "97587f9d511af15bce6295a15b10c43f504b16fcddf22db9c87356df17ffff3f",
            "xet": "3a8e7c111002fb9bf18c1ce77693f5809636ca25807e8b8c6e7d9d6af6ac2799"
        },
        "model-00004-of-00006.safetensors": {
            "bytes": 4954847392,
            "sha256": "ed34a72606341f8774d21661ad8ec9e59deffad8c63ceebd2f6db86f163bee7d",
            "xet": "e3ac1c12954c3197de6410f5b4cf6e0fb9bb7b9f4abb70896efdd90430e6005f"
        },
        "model-00005-of-00006.safetensors": {
            "bytes": 4954847392,
            "sha256": "657a6388cfe547498159dfb6507b9c1ead09a6fbab154c22942bbf963aef4208",
            "xet": "d0f69965dd1cc2b44b15fe4b618f940c3c28e80e6793647b51a3c0b00a4572ff"
        },
        "model-00006-of-00006.safetensors": {
            "bytes": 4734533160,
            "sha256": "3dbbc07addfc989662fd6bf88798970b278c98630f88eed5d23256fc99365dae",
            "xet": "9c84142326e00936df8146d3a207c015f564d5fbbc977bd2d1dc5a6a98edd3d1"
        },
        "model.safetensors.index.json": {
            "bytes": 47472,
            "sha256": "425811015c8708208c9efc04c4cfae250c7927a1b04c99dda5a9121caf4bf77a",
            "git": "0e9b53532550dfddbf42730aeeb499a3bb7a707f"
        },
        "tokenizer.json": {
            "bytes": 7031645,
            "sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "git": "443909a61d429dff23010e5bddd28ff530edda00"
        },
        "tokenizer_config.json": {
            "bytes": 7305,
            "sha256": "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4",
            "git": "acee076f49bf3c0298e15de0909d1da7b392f0c3"
        },
        "vocab.json": {
            "bytes": 2776833,
            "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            "git": "4783fe10ac3adce15ac8f358ef5462739852c569"
        }
    }
}
REV=PIN["revision"]
MODEL=PIN["model"]


def expected():
    return {k:dict(bytes=v["bytes"],sha256=v["sha256"]) for k,v in PIN["files"].items()}


def check_record(data):
    if data != expected():
        raise ValueError("checkpoint manifest differs from pinned byte hashes")


def measure(root):
    root=Path(root)
    if root.name!=REV or root.parent.name!="snapshots":
        raise ValueError("unexpected local revision")
    files={}
    for name,want in sorted(PIN["files"].items()):
        path=root/name
        size=path.stat().st_size
        if size!=want["bytes"]:
            raise ValueError("checkpoint size mismatch "+name)
        with path.open("rb") as f:
            value=hashlib.file_digest(f,"sha256").hexdigest()
        if value!=want["sha256"]:
            raise ValueError("checkpoint payload mismatch "+name)
        files[name]=dict(bytes=size,sha256=value)
    check_record(files)
    return files
