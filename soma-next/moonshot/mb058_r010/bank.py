"""Frozen public-only Rust inputs. No solutions, hidden examples or model answers."""
from pathlib import Path
import json,math,random,re,statistics
from collections import Counter
import worker as w

BASE=Path(__file__).resolve().parents[3]/"a100-forge"
PUBLIC={"fresh_infill":"28df1fbfd0ecf7f4d11758b09abb05a344b479507da576b10d714e8bc77f439d",
        "public_witness":"cc9f8e0a6d72afb874c6c49291f7bfb0887b4e506a595570245e558794c1b0b8"}


def build():
    modules=[]
    truth=[]
    for p,(folder,digest) in enumerate(PUBLIC.items()):
        b=(BASE/folder/"public.json").read_bytes()
        w.check(w.sha(b)==digest,"source")
        rows=json.loads(b)
        for block in range(8):
            family=rows[block*8:block*8+8]
            rng=random.Random(f"{w.SEED}/{folder}/{block}")
            rng.shuffle(family)
            queries=[]
            code=[]
            for label,row in zip(w.LETTERS,family,strict=True):
                k=row["id"]
                text=row["task"]
                instruction=f"Repair `{k}` in this Rust 2021 crate. "
                w.check(text.startswith(instruction),"instruction")
                query=text.split("\n",1)[0][len(instruction):]
                src=text.split("```rust\n")[1].split("```")[0]
                w.check(src.startswith("pub fn "+k+"("),"name")
                code.append(src.replace("pub fn "+k+"(","pub fn "+label+"(",1))
                queries.append(dict(panel=p,stratum=block,candidate=k,request=query,gold=len(code)-1))
            rng.shuffle(queries)
            modules.append(dict(source="\n".join(code),queries=[r["request"] for r in queries]))
            truth.append((code,queries))
    # Independent arrival stress, same public queries. Never add to primary denominator.
    for j,source in enumerate(w.SPARSE,16):
        modules.append(dict(source=modules[source]["source"],queries=modules[source]["queries"][:w.WIDTHS[j]]))
        code,queries=truth[source]
        truth.append((code,queries[:w.WIDTHS[j]]))
    return modules,truth


def bm25(texts,q,allowed):
    def words(x):return Counter(re.findall("[a-z0-9]+",x.lower()))
    rows=list(map(words,texts))
    mean=statistics.mean(sum(d.values()) for d in rows)
    def score(j):
        d=rows[j]
        return sum(math.log(9/(.5+sum(t in a for a in rows)))*d[t]*2.2/(d[t]+1.2*(.25+.75*sum(d.values())/mean))
                   for t in words(q))
    return max(allowed,key=score)


def baseline(truth):
    output=[]
    for code,queries in truth:
        for row in queries:
            q=row["request"]
            lexical=bm25(code,q,range(8))
            def pieces(text):
                return set(re.findall(r"[a-z][a-z0-9_]*",text.casefold()))
            def coverage(j):
                identifiers=pieces(code[j].split("->")[0].split("(",1)[1])
                identifiers-=set(("i64","mut","usize","i32"))
                return len(identifiers&pieces(q))/max(len(identifiers),1)
            top=max(map(coverage,range(8)))
            tied=[j for j in range(8) if coverage(j)==top]
            output.append(dict(**row,lexical=lexical,signature=bm25(code,q,tied)))
    return output
