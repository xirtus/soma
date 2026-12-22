"""Assemble a local pack root from pinned sources and the r007 bank. Never submit."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"a100-forge"))
from moonshot_lane import closure

RUNNER="experiment_mb072_r008_grammar.py"
BANK="mb072_r007.safetensors"
PRIOR=ROOT/"colab_20261214/014a-mb072-r007"
SOURCE_SHA="a32f76b1ce3b8d065d5869a32e9be67045d7d2de5b07d328f287898ff0c38204"
BANK_SHA="4649b3df09159645663528f4206b4dd34b2bffc0c4111b360ee62145d855f464"


def prepare(path):
    files=closure(ROOT,[RUNNER])
    files[BANK]=(PRIOR/BANK).read_bytes()
    expected=json.loads((PRIOR/"job.json").read_text())["hashes"]|{RUNNER:SOURCE_SHA,BANK:BANK_SHA}
    if expected!={name:sha256(raw).hexdigest() for name,raw in files.items()} or len(files)!=7:
        raise ValueError("staging drift")
    path.mkdir(exist_ok=True)
    if set(p.name for p in path.iterdir())-set(files):
        raise ValueError("unexpected stage files")
    for name,data in files.items():
        dest=path/name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
    if closure(path,[RUNNER,BANK])!=files:
        raise ValueError("staged bytes differ")
    print("staged",len(files),"files",sum(map(len,files.values())),"bytes in",path)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    prepare(parser.parse_args().path)
