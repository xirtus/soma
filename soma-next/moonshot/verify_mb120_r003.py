"""Local-only C++17 validation. Model output never runs without macOS confinement."""
import argparse
from collections import Counter
import concurrent.futures
import functools
import itertools
import json
import math
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time

import experiment_mb120_r003_cpp_transfer as exp

REFERENCE = [
    "auto n=std::max(0LL,std::min(x,y)); return n*(n+1)/2-z;",
    "return std::max({0LL,std::min(y,z)-x,x-std::max(y,z)});",
    "return std::min(std::abs(x-y),std::abs(z));",
    "return z ? std::abs(x-y)/z : -1;",
    "return std::clamp(x,-std::abs(y),std::abs(y))*z;",
    "long long s=z; for(auto i=std::min(x,y);i<=std::max(x,y);i+=2)s+=i;return s;",
    "return x+y+z-std::min({x,y,z})-std::max({x,y,z});",
    "auto d=std::abs(z);return d ? ((x+y)%d+d)%d : 0;",
    "long long n=0;for(auto i=std::min(x,y);i<=std::max(x,y);i++) n+=i%3==0 && i!=z; return n;",
    "if((x>0)+(y>0)+(z>0)!=2)return x+y+z;return x<=0? y*z : y<=0?x*z:x*y;",
    "auto n=std::abs(x*y+z);long long s=0;while(n){s+=n%10;n/=10;}return s;",
    "return ((x+y-z)%24+24)%24;",
    "long long s=0;for(auto x:v)s+=std::abs(x-k);return s;",
    "long long s=0;for(long long x:v)s+=std::clamp(x,-std::abs(k),std::abs(k));return s;",
    "long long s=0;for(auto x:v)s+=x*k++;return s;",
    "if(!k)return v.size();long long s=0;for(auto x:v)s+=x/k;return s;",
    "if(v.size()<2)return k;int d=0;for(size_t i=1;i<v.size();i++)d=std::max(d,std::abs(v[i]-v[i-1]));return d;",
    "long long s=0;for(auto x:v)if(x>k)s+=(x-k)*(x-k+1)/2;return s;",
    "int cur=0,best=0;for(auto x:v){cur=x>k?cur+1:0;best=std::max(best,cur);}return best;",
    "for(int i=int(v.size())-1;i>=0;i--)if(v[i]==k)return i;return -1;",
    "int c=0;for(size_t i=1;i<v.size();i++)c+=v[i]-v[i-1]>k;return c;",
    "long long s=0;for(size_t i=0;i<v.size();i++)if(v[i]==k&&(i==0||v[i-1]!=k)&&(i+1==v.size()||v[i+1]!=k))s+=k;return s;",
    "long long s=k;int sign=1;for(auto x:v){s+=x*sign;sign=-sign;}return s;",
    "long long s=0;for(auto x:v){s+=x;if(s<k)s=0;}return s;"
]


def answers_scalar(x,y,z):
    lo,hi=sorted((x,y))
    positive=[t for t in (x,y,z) if t>0]
    return [
        sum(range(1,min(x,y)+1))-z,
        min(abs(x-i) for i in range(min(y,z),max(y,z)+1)),
        min(abs(x-y),abs(z)),
        int(abs(x-y)/z) if z else -1,
        min(abs(y),max(-abs(y),x))*z,
        sum(range(lo,hi+1,2))+z,
        sorted((x,y,z))[1],
        (x+y)%abs(z) if z else 0,
        sum(i%3==0 and i!=z for i in range(lo,hi+1)),
        math.prod(positive) if len(positive)==2 else x+y+z,
        sum(map(int,str(abs(x*y+z)))),
        (x+y-z)%24,
    ]


def answers_vector(v,k):
    gaps=[a-b for a,b in zip(v[1:],v)]
    carry=0
    for x in v:
        carry=carry+x if carry+x>=k else 0
    return [
        sum(abs(x-k) for x in v),
        sum(max(-abs(k),min(abs(k),x)) for x in v),
        sum(x*(k+i) for i,x in enumerate(v)),
        sum(int(x/k) for x in v) if k else len(v),
        max(map(abs,gaps),default=k),
        sum(sum(range(1,x-k+1)) for x in v),
        max((len(list(g)) for yes,g in itertools.groupby(v,key=lambda x:x>k) if yes),default=0),
        max((i for i,x in enumerate(v) if x==k),default=-1),
        sum(d>k for d in gaps),
        sum(x for p,x,n in zip([None]+v,v,v[1:]+[None]) if x==k and p!=k and n!=k),
        k+sum(v[::2])-sum(v[1::2]),
        carry,
    ]


@functools.lru_cache()
def examples():
    rng=random.Random(301217)
    scalars=list(itertools.product([-50,-3,-1,0,1,3,50],repeat=3))
    scalars.extend(tuple(rng.randint(-50,50) for _ in range(3)) for _ in range(64))
    arrays=[(v,k) for k in [-50,-3,-1,0,1,3,50] for v in
            [[],[k],[k,k],[k,k,k,2,k],[k,0,k],[50,-50],[-2,0,4,-2,0],[1]*20,list(range(-10,10))]]
    arrays.extend(([rng.randint(-50,50) for _ in range(rng.randint(0,20))],rng.randint(-50,50)) for _ in range(96))
    return [(args,answers_scalar(*args)) for args in scalars],[(args,answers_vector(*args)) for args in arrays]


def harness(i):
    task=exp.tasks()[i]
    name=task["id"]
    cases=examples()[int(i>=12)]
    if i<12:
        rows=','.join("{%d,%d,%d,%d}"%(*args,values[i]) for args,values in cases)
        code="long long a[][4]={"+rows+"};for(auto& r:a)if("+name+"(r[0],r[1],r[2])!=r[3])return 1;"
    else:
        rows=','.join("{"+str(v).replace("[","{").replace("]","}")+",%d,%d}"%(k,values[i-12])
                      for (v,k),values in cases)
        code="struct Entry{std::vector<int> v;long long k,a;};Entry a[]={"+rows+"};for(const auto& r:a)if("+name+"(r.v,r.k)!=r.a)return 1;"
    return '\nint main(){'+code+'return std::puts("verified_120003")<0;}\n'


def normalized(text):
    code=text.strip()
    match=re.fullmatch(r"```(?:cpp|c\+\+|cxx|C\+\+)?[ \t]*\r?\n([\s\S]*?)\r?\n[ \t]*```",code)
    if match and "```" not in match[1]:
        return match[1].strip(),True
    return code,False


def allowed(i,code):
    # One definition, exact signature and pure arithmetic/container subset.
    # Neither preprocessor nor strings, escapes, comments or global scope.
    if len(code)>6000 or not re.fullmatch(r"[A-Za-z0-9_ \t\r\n{}(),;.?:+*%&|^!<>=/\[\]\-]+",code):
        return False
    if any(x in code for x in ("//","/*","*/","__","<:","<%","%>","%:")):
        return False
    sig=exp.tasks()[i]["signature"]
    if "".join(code.partition("{")[0].split())!="".join(sig.split()) or not code.endswith("}"):
        return False
    level=0
    for j,c in enumerate(code[code.index("{"):]):
        level+=(c=="{")-(c=="}")
        if level<=0 and j+1!=len(code)-code.index("{"):
            return False
    if level!=0 or re.search(r"\b(?:asm|extern|static|thread_local|new|delete|namespace|class|struct|union|volatile|throw|try|catch|using|typedef|operator|reinterpret_cast|const_cast|template|decltype|alignas|typeid|goto|register|main)\b",code):
        return False
    calls=set(re.findall(r"\b([a-zA-Z_]\w*)\s*\(",code))
    return calls<={exp.tasks()[i]["id"],"if","for","while","return","abs","labs","llabs","min","max","clamp",
                   "size","empty","at","front","back","begin","end","cbegin","cend","int","size_t",
                   "accumulate","count","count_if","find","distance","max_element","min_element","swap","sort","pow"}


EXEC_POLICY="""(version 1)
(deny default)
(allow process-exec (literal (param "TEST")))
(allow file-read* file-map-executable)
(deny file-read* (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var") (subpath "/private/etc") (subpath "/opt"))
(allow file-read* (literal (param "TEST")))
(allow sysctl-read)
"""
COMPILE_POLICY="""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read* (subpath "/Users") (subpath "/Volumes") (subpath "/private/var/folders") (subpath "/private/tmp"))
(allow file-read* file-write* (subpath (param "RW")) (literal "/dev/null"))
"""
HEADER="".join("#include <"+h+">\n" for h in ("vector","algorithm","numeric","cmath","cstdlib","cstdio","cstddef","climits"))


@functools.lru_cache()
def tools():
    if sys.platform!="darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise RuntimeError("macOS sandbox-exec required")
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"reap-src"/"evals"))
    from soma_evals import verify
    clang=subprocess.check_output(["/usr/bin/xcrun","--find","clang++"],text=True,timeout=10).strip()
    sdk=subprocess.check_output(["/usr/bin/xcrun","--show-sdk-path"],text=True,timeout=10).strip()
    return verify,clang,sdk


def run(i,code,debug=False):
    if not allowed(i,code):
        return "outside_function_subset"
    verify,clang,sdk=tools()
    with tempfile.TemporaryDirectory(prefix="mb120-") as tmp:
        work=Path(tmp).resolve()
        env=dict(PATH="/usr/bin:/bin",HOME=str(work),TMPDIR=str(work),LANG="C")
        source=work/"check.cpp"
        binary=work/"check"
        source.write_text(HEADER+code+harness(i))
        cmd=[clang,"-isysroot",sdk,"-std=c++17","-pedantic-errors","-O0","-ftrapv","-Werror=return-type",
             "-ferror-limit=2",str(source),"-o",str(binary)]
        profile="/usr/bin/sandbox-exec -D RW={rw} -p "+shlex.quote(COMPILE_POLICY)
        rc,log,_,timeout=verify._run(cmd,work,env,15,profile,rw=work)
        if rc or timeout:
            if debug:print(log[:1000])
            return "compile_timeout" if timeout else "compile_error"
        profile="/usr/bin/sandbox-exec -D TEST="+shlex.quote(str(binary))+" -p "+shlex.quote(EXEC_POLICY)
        rc,log,_,timeout=verify._run([str(binary)],work,env,2,profile,rw=work)
        if debug and (rc or log.strip()!="verified_120003"):print(rc,repr(log[:800]))
        return "timeout" if timeout else "pass" if rc==0 and log.strip()=="verified_120003" else "wrong_or_crash"


def controls(negative=False):
    tools()
    tasks=exp.tasks()
    if len(REFERENCE)!=len(tasks) or len({t["id"] for t in tasks})!=24:
        raise ValueError("wrong panel size")
    for task in tasks:
        for arm in exp.ARMS:
            if task["id"] in str(exp.training(arm)):
                raise ValueError("training overlap")
    for arm in ("concept_rp","format_rp"):
        if "C++" in str(exp.training(arm)):
            raise ValueError("language leak")
    if set(exp.TRAIN_DOMAINS.values()) & (set(exp.HELD_OUT_DOMAINS.values())|set(exp.FRESH.values())):
        raise ValueError("calibration overlap")
    def check(i):
        prefix=tasks[i]["signature"]
        good=prefix+" { "+REFERENCE[i]+" }"
        if run(i,good)!="pass":
            raise RuntimeError(f"reference failed {tasks[i]['id']}")
        if negative and run(i,prefix+" { return 0; }")!="wrong_or_crash":
            raise RuntimeError("constant accepted or verifier failure")
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(check,range(len(tasks))))
    if negative:
        sig=tasks[0]["signature"]
        valid=sig+" { return 0; }"
        for bad in ("#define NDEBUG\n"+valid,valid+" int main(){}",sig+" { std::exit(0); }",
                    sig+" { return 0; } //",sig+" { abort(); }",valid+"\n"+valid):
            if allowed(0,bad):
                raise RuntimeError("unsafe code admitted")
        fenced="```cpp\n"+valid+"\n```"
        assert normalized(fenced)==(valid,True) and normalized("note: "+fenced)[1] is False
        assert run(0,sig+" { for(;;){} }")=="timeout"
    print("PASS independent scalar/vector controls",list(map(len,examples())),"cases per function",flush=True)


def validate(info):
    current=json.loads(json.dumps(exp.contract()))
    if info.get("contract")!=current or info.get("complete") is not True:
        raise ValueError("wrong generation protocol")
    tasks=exp.tasks()
    pairs={(a,s,t["id"]) for a in exp.ARMS for s in current["systems"] for t in tasks}
    lookup={t["id"]:t for t in tasks}
    for r in info["rows"]:
        pairs.remove((r["arm"],r["system"],r["id"]))
        if (exp.digest(r["text"].encode())!=r["sha256"] or
            not 0<len(r["tokens"])<=exp.CAP or type(r["truncated"]) is not bool or
            lookup[r["id"]]["user"] not in r["prompt"] or current["systems"][r["system"]] not in r["prompt"]):
            raise ValueError("row drift")
    if pairs:
        raise ValueError("incomplete generation set")
    for arm in exp.ARMS:
        meta=info["metrics"][arm]
        if meta["bytes"]!=(0 if arm=="stock" else 127408):
            raise ValueError("unexpected cartridge length")
        for group,domains in (("rust",exp.HELD_OUT_DOMAINS),("fresh",exp.FRESH)):
            drift=meta["drift"][group]
            base=info["metrics"]["stock"]["drift"][group]["ppl"]
            if (set(drift["losses"])!=set(domains) or
                not math.isclose(math.exp(sum(drift["losses"].values())/len(domains)),drift["ppl"]) or
                not math.isclose(100*(drift["ppl"]/base-1),drift["pct"],abs_tol=1e-8)):
                raise ValueError("incorrect drift")


def summarize(rows,metrics):
    summary={}
    for arm in exp.ARMS:
        summary[arm]={}
        for sysname in ("original","strong"):
            subset=[r for r in rows if r["arm"]==arm and r["system"]==sysname]
            summary[arm][sysname]=dict(n=len(subset),strict=sum(r["strict"] for r in subset),
                normalized=sum(r["normalized"] for r in subset),fenced=sum(r["fenced"] for r in subset),
                related=sum(r["normalized"] and r["related"] for r in subset),
                unrelated=sum(r["normalized"] and not r["related"] for r in subset),
                reasons=dict(Counter(r["reason"] for r in subset)))
    comparisons={}
    for arm,placebo in (("mixed","format"),("concept_rp","format_rp")):
        drift={k:v["pct"] for k,v in metrics[arm]["drift"].items()}
        valid=all(abs(x)<=.45 for x in drift.values())
        pairs={}
        for control in ("stock",placebo):
            pair={}
            for metric in ("strict","normalized"):
                def successes(label):
                    return {r["id"] for r in rows if r["arm"]==label and r["system"]=="strong" and r[metric]}
                a,b=successes(arm),successes(control)
                pair[metric]=dict(gains=sorted(a-b),losses=sorted(b-a),net=len(a)-len(b))
                valid &= len(a)-len(b)>=(3 if metric=="normalized" else 0)
            pairs[control]=pair
        comparisons[arm]=dict(verdict="FOLLOW_UP" if valid else "NO_TRANSFER_SIGNAL",drift_pct=drift,vs=pairs)
    return summary,comparisons


def score(path):
    raw=path.read_bytes()
    info=json.loads(raw)
    validate(info)
    sha=exp.digest(raw)
    receipt=path.parent/"receipt.json"
    job=path.parent/"job.json"
    if receipt.exists() or job.exists():
        worker=json.loads(receipt.read_bytes())
        spec=json.loads(job.read_bytes())
        if (not worker["complete"] or worker["output_hashes"][path.name]!=sha or
            spec["hashes"][Path(exp.__file__).name]!=info["contract"]["generator_sha256"]):
            raise ValueError("bad job evidence")
        info["verified_job"]=spec["id"]
    started=time.monotonic()
    controls()
    ids={t["id"]:i for i,t in enumerate(exp.tasks())}
    requests={}
    for r in info["rows"]:
        code,r["fenced"]=normalized(r["text"])
        i=ids[r["id"]]
        r["related"]=exp.tasks()[i]["related"]
        if not r["truncated"]:
            requests[i,code]=None
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        status=dict(zip(requests,pool.map(lambda x:run(*x),requests)))
    for r in info["rows"]:
        code,_=normalized(r["text"])
        r["reason"]="truncated" if r["truncated"] else status[ids[r["id"]],code]
        r["normalized"]=r["reason"]=="pass"
        r["strict"]=r["normalized"] and not r["fenced"]
    summary,comparisons=summarize(info["rows"],info["metrics"])
    info.update(summary=summary,comparisons=comparisons,input_sha256=sha,
        verifier_sha256=exp.digest(Path(__file__).read_bytes()),seconds_local=time.monotonic()-started,
        verifier="macOS sandbox-exec clang++ -std=c++17; exact signature, single pure-function subset, "
        "no comments or directives. 407 scalar or 159 vector inputs. Positive reference controls checked. "
        "Strict raw and normalized (only one Markdown wrapper removed). Truncation always fails. "
        "Do not infer general transfer, contamination-free pretraining, or statistical significance.")
    print(json.dumps([summary,comparisons],indent=2))
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--out",type=Path)
    options=parser.parse_args()
    if options.self_test:
        controls(True)
    elif options.input and options.out and options.input.resolve()!=options.out.resolve():
        result=score(options.input)
        options.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    else:
        parser.error("supply --self-test or distinct --input and --out")
