"""Mac-only sandbox scorer. Never add this file or tests to the GPU bundle."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import base64
import functools
from itertools import combinations,groupby,product
import json
import math
from pathlib import Path
import random
import re
import shlex
import struct
import tempfile
import time
import zlib

import experiment_mb120_r004_format as exp
import verify_mb120_r003 as old

digest=exp.prior.digest
FILES={"experiment_mb120_r004_format.py":"877bbfd2e0a81794601827e6b5271bc2c8ac09b40c858082ff3c5b059dbca1be",
       "experiment_mb120_r003_cpp_transfer.py":"b1077bce2c18f1f9b37d9066820f445b191bb2ce7f754d48647dff7f7b77f41c"}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def scalar(i,x,y,z):
    v=x,y,z
    a,b,c=sorted(v)
    if i==0:return a>0 and a+b>c
    if i==1:return math.gcd(*v)
    if i==2:return sum(2*t==sum(v) for t in v)
    if i==3:return sum(t%2 for t in v)
    if i==4:return x+z==2*y
    if i==5:return x+sum(range(y,y+abs(z)))
    if i==6:return sum(sum(v)%j==0 for j in range(1,abs(sum(v))+1))
    if i==7:return sum(min(x,y)<=j*j<=max(x,y) for j in (1,2,3))
    if i==8:return math.ceil(abs(x-y)/abs(z)) if z else -(x!=y)
    if i==9:return sum(v)//3
    if i==10:
        seq=[x,y]
        for _ in range(abs(z)): seq.append(seq[-1]+seq[-2])
        return seq[abs(z)]
    if i==11:return sum(x*t+y>0 for t in range(1,abs(z)+1))
    if i==12:return sum(t**3 for t in v)
    if i==13:return bin(sum(map(abs,v))).count("1")
    if i==14:
        s=str(abs(100*x+10*y+z))
        return s==s[::-1]
    if i==15:return math.lcm(x,y)+z
    if i==16:return min((y,z),key=lambda t:(abs(t-x),t))
    if i==17:return sum(t==j for j,t in enumerate(v))
    if i==18:return sum(v) in {2,3,5,7,11,13,17,19,23,29,31}
    if i==19:return (x-z)**2+(y-z)**2
    if i==20:return sum(0<=z-j<=abs(y) for j in range(abs(x)+1))
    if i==21:return b if a==b or b==c else -99
    if i==22:return z+next(n for n in range(5) if abs(x)//(2**n)<=abs(y))
    if i==23:return min(x*j*j+y*j+z for j in range(-4,5))
    if i==24:return str(abs(x*y)).count(str(abs(z)%10))
    if i==25:return sum(t for t in range(1,abs(z)+1) if x%t==0 and y%t==0)
    if i==26:return (0,1,3,6)[len(set(v))]
    if i==27:return math.ceil(math.sqrt(abs(x*y+z)))
    raise ValueError(i)


def vector(i,v,k):
    n=len(v)
    if i==28:return len(set(v))
    if i==29:return sum(x+y==k for x,y in combinations(v,2))
    if i==30:return sum(sum(v[a:b])==k for a,b in combinations(range(n+1),2))
    if i==31:return next((j for j in range(n) if sum(v[:j])==sum(v[j+1:])), -1)
    if i==32:
        a=[x for x in v if x!=k]
        return a==a[::-1]
    if i==33:return max([0]+[sum(v[a:b]) for a,b in combinations(range(n+1),2)])
    if i==34:return sorted(set(v))[-2] if len(set(v))>1 else k
    if i==35:return sum(v.count(x)==1 for x in v)
    if i==36:return next((j for j in range(n) if sum(v[:j+1])+k<0),-1)
    if i==37:
        a=[x for x in v if x]
        return sum(x*y<0 for x,y in zip(a,a[1:]))
    if i==38:return sum((x-k)**2 for x in v)
    if i==39:return sum(all(x>y for y in v[:j]) for j,x in enumerate(v))
    if i==40:return any(v[a]==v[b] and b-a<=abs(k) for a,b in combinations(range(n),2))
    if i==41:return sum((s%k==0 if k else s==0) for s in [sum(v[:j+1]) for j in range(n)])
    if i==42:return max([0]+[y-x for x,y in combinations(v,2)])
    if i==43:return next((j for j,x in enumerate(v) if v.count(x)==2),-1)
    if i==44:return not v or any(list(a)==sorted(a) for a in (v[:j]+v[j+1:] for j in range(n)))
    if i==45:return sum(max(v[:j+1])-x for j,x in enumerate(v))
    if i==46:return sum(max(v[j:j+k]) for j in range(n-k+1)) if 0<k<=n else 0
    if i==47:return sum(a<b<c for a,b,c in combinations(v,3))
    if i==48:return next(x for x in range(1,11) if x not in v)
    if i==49:return len(set(v[:k])&set(v[k:])) if 0<=k<=n else 0
    if i==50:return sum(x for j,x in enumerate(v) if j%2==x%2)
    if i==51:return sum(x<y>z for x,y,z in zip(v,v[1:],v[2:]))
    if i==52:return max((len(list(g)) for _,g in groupby(v)),default=0)
    if i==53:return next((j for j in range(n+1) if sum(v[:j])>=k),-1)
    if i==54:return max((x*y for x,y in combinations(v,2)),default=k)
    if i==55:return sum(x>y for x,y in combinations(v,2))
    raise ValueError(i)


@functools.lru_cache()
def examples(i):
    rng=random.Random(120004)
    if i<28:
        xs=list(product((-12,-3,-2,-1,0,1,2,3,12),repeat=3))
        xs.extend(tuple(rng.randint(-12,12) for _ in range(3)) for j in range(300))
        return [(x,y,z,int(scalar(i,x,y,z))) for x,y,z in dict.fromkeys(xs)]
    vectors=[(),(0,),(1,),(-1,),(9,9),(-9,9),(1,2,3,4),(-2,-3,-1),(2,-1,2,0,2),
             (-1,0,0,2,-2),(0,)*14,tuple(range(-7,7)),tuple(range(6,-8,-1)),(1,1,2,2,3,3)]
    pairs=list(product(vectors,(-9,-2,-1,0,1,2,3,4,9)))
    pairs.extend((tuple(rng.randint(-4,4) for _ in range(rng.randint(0,14))),rng.randint(-9,9)) for _ in range(180))
    return [(v,k,int(vector(i,v,k))) for v,k in dict.fromkeys(pairs)]


def harness(task):
    i=task["group"]
    if i<28:
        data=",".join("{%d,%d,%d,%d}"%row for row in examples(i))
        decl="const long long items[][4]={"+data+"};"
        test=task["id"]+"(r[0],r[1],r[2]) != r[3]"
    else:
        data=",".join("{%d,%d,%d,%s}"%(k,y,len(v),",".join(map(str,v))) for v,k,y in examples(i))
        decl="const int items[][17]={"+data+"};"
        test=task["id"]+"(std::vector<int>(r+3,r+3+r[2]),r[0]) != r[1]"
    return '\nint main(){'+decl+'for(const auto& r:items){ if('+test+')return 1; } std::puts("verified_120004");}\n'


def cleanup(code):
    # Only redundant, supplied angle headers at the very start and comments.
    # No line splicing, trigraphs, literals, or raw strings in this subset.
    if any(t in code for t in ("\\","??",'"',"'","\x00")):
        return code
    text=re.sub(r"//[^\r\n]*|/\*[\s\S]*?\*/"," ",code).strip()
    while True:
        m=re.match(r"^#[ \t]*include[ \t]*<([a-z]+)>[ \t]*\r?\n",text)
        if not m or "#include <"+m[1]+">\n" not in old.HEADER:
            return text
        text=text[m.end():].strip()


def allowed(task,code):
    if len(code)>6000 or "{" not in code or not code.endswith("}") or not re.fullmatch(
            r"[A-Za-z0-9_ \t\r\n{}(),;.?:+*%&|^!<>=/\[\]\-]+",code):
        return False
    if any(x in code for x in ("//","/*","*/","__","<:","<%","%>","%:","??")):
        return False
    if re.findall(r"\w+|[^\s\w]",code.split("{",1)[0])!=re.findall(r"\w+|[^\s\w]",task["signature"]):
        return False
    level=0
    for j,ch in enumerate(code[code.index("{"):],start=code.index("{")):
        level+=(ch=="{")-(ch=="}")
        if level<=0 and j!=len(code)-1:
            return False
    if level or re.search(r"\b(?:asm|extern|static|thread_local|new|delete|namespace|class|struct|union|volatile|throw|try|catch|using|typedef|operator|reinterpret_cast|const_cast|template|decltype|alignas|typeid|goto|register|main)\b",code):
        return False
    # No indirect calls or arbitrary symbol references. Permit local names only after
    # a primitive declaration. Restrict std:: to this known subset too.
    body=code[code.index("{"):]
    names={"std","vector","int","long","signed","unsigned","size_t","double","bool","char","const","auto",
           "for","while","do","if","else","return","continue","break","true","false","static_cast",
           "abs","labs","llabs","min","max","clamp","size","empty","at","front","back","begin","end","cbegin","cend",
           "accumulate","count","count_if","find","distance","max_element","min_element","swap","sort","pow","sqrt",
           "ceil","floor","round","gcd","lcm","push_back","reverse","unique","is_sorted","INT_MIN","INT_MAX",
           "LLONG_MIN","LLONG_MAX","numeric_limits","lowest","LL","ll","L","l",task["id"]}
    if re.search(r"\bstd\s*::\s*(\w+)",body) and not set(re.findall(r"\bstd\s*::\s*(\w+)",body))<=names:
        return False
    # Permit primitive local variables. Check initial and comma-separated declarations.
    permitted=names|({"x","y","z"} if task["group"]<28 else {"v","k"})
    variables=set(re.findall(r"\b(?:int|long\s+long|long|size_t|bool|auto|double|char|vector\s*<\s*(?:long long|int)\s*>)\s*[& ]+\s*([a-zA-Z_]\w*)",body))
    variables.update(re.findall(r",\s*([a-zA-Z_]\w*)\s*(?==(?!=)|,|;)",body))
    if not set(re.findall(r"\b[a-zA-Z_]\w*",body))<=permitted|variables:
        return False
    if (variables & (names-{"long","int"})) or re.search(r"\b(?:auto|const)\s*[*]",body):
        return False
    # Only declared functions in the small subset may be invoked.
    if not set(re.findall(r"\b([a-zA-Z_]\w*)\s*\(",code))<=names:
        return False
    if re.search(r"(?:\)|\])\s*\(",body):
        return False
    return not re.search(r"\b(?:system|exec\w*|popen|fork|open|fopen|exit|abort|puts|printf|scanf|read|write|socket|stdin|stdout|stderr|getenv|setenv|signal|malloc|free|remove|rename)\b",body)


def execute(task,code):
    if not allowed(task,code):
        return "outside_function_subset"
    verify,clang,sdk=old.tools()
    with tempfile.TemporaryDirectory(prefix="mb120-r004-") as tmp:
        work=Path(tmp).resolve()
        env=dict(PATH="/usr/bin:/bin",HOME=str(work),TMPDIR=str(work),LANG="C")
        source=work/"check.cpp"
        binary=work/"check"
        source.write_text(old.HEADER+code+harness(task))
        cmd=[clang,"-isysroot",sdk,"-std=c++17","-pedantic-errors","-O0","-ftrapv","-Werror=return-type",
             "-ferror-limit=2",str(source),"-o",str(binary)]
        profile="/usr/bin/sandbox-exec -D RW={rw} -p "+shlex.quote(old.COMPILE_POLICY)
        rc,_,_,timeout=verify._run(cmd,work,env,15,profile,rw=work)
        if rc or timeout:
            return "compile_timeout" if timeout else "compile_error"
        profile="/usr/bin/sandbox-exec -D TEST="+shlex.quote(str(binary))+" -p "+shlex.quote(old.EXEC_POLICY)
        rc,log,_,timeout=verify._run([str(binary)],work,env,2,profile,rw=work)
        return "timeout" if timeout else "pass" if rc==0 and log.strip()=="verified_120004" else "wrong_or_crash"

# Local positive controls, written separately from Python label generation.
BODIES=[
"return x+y>z && x+z>y && y+z>x;",
"return std::gcd(x,std::gcd(y,z));",
"return (x==y+z)+(y==x+z)+(z==x+y);",
"return (x%2!=0)+(y%2!=0)+(z%2!=0);",
"return y-x==z-y;",
"for(int i=0;i<std::abs(z);i++){x+=y;y++;}return x;",
"int n=std::abs(x+y+z),c=0;for(int j=1;j<=n;j++)c+=n%j==0;return c;",
"int c=0;for(int j=1;j*j<=std::max(x,y);j++)c+=j*j>=std::min(x,y);return c;",
"if(x==y)return 0;if(!z)return -1;return (std::abs(x-y)+std::abs(z)-1)/std::abs(z);",
"return std::floor((x+y+z)/3.0);",
"for(int i=0;i<std::abs(z);i++){auto t=x+y;x=y;y=t;}return x;",
"int c=0;for(int j=1;j<=std::abs(z);j++)if(x*j+y>0)c++;return c;",
"return x*x*x+y*y*y+z*z*z;",
"int c=0;for(int j=std::abs(x)+std::abs(y)+std::abs(z);j>0;j/=2)c+=j%2;return c;",
"int n=std::abs(100*x+10*y+z),r=0;for(int j=n;j;j/=10)r=r*10+j%10;return n==r;",
"return z+std::lcm(x,y);",
"if(y>z)std::swap(y,z);return std::abs(y-x)<=std::abs(z-x)?y:z;",
"return (x==0)+(y==1)+(z==2);",
"int n=x+y+z;if(n<2)return 0;for(int i=2;i*i<=n;i++)if(n%i==0)return 0;return 1;",
"return (x-z)*(x-z)+(y-z)*(y-z);",
"int c=0;for(int a=0;a<=std::abs(x);a++)for(int b=0;b<=std::abs(y);b++)c+=a+b==z;return c;",
"if(x==y||x==z)return x;return y==z?y:-99;",
"x=std::abs(x);while(x>std::abs(y)){x/=2;z++;}return z;",
"long long a=z;for(int i=-4;i<=4;i++)a=std::min(a,x*i*i+y*i+z);return a;",
"int n=std::abs(x*y),c=0;do{c+=n%10==std::abs(z)%10;n/=10;}while(n);return c;",
"int s=0;for(int i=1;i<=std::abs(z);i++)if(x%i==0&&y%i==0)s+=i;return s;",
"if(x==y&&y==z)return 1;return x==y||x==z||y==z?3:6;",
"int n=0;while(n*n<std::abs(x*y+z))n++;return n;",
"int c=0;for(int i=0;i<v.size();i++)c+=std::count(v.begin(),v.begin()+i,v[i])==0;return c;",
"int c=0;for(int i=0;i<v.size();i++)for(int j=0;j<i;j++)c+=v[i]+v[j]==k;return c;",
"int c=0;for(int i=0;i<v.size();i++){int s=0;for(int j=i;j<v.size();j++){s+=v[j];c+=s==k;}}return c;",
"int a=0,b=std::accumulate(v.begin(),v.end(),0);for(int i=0;i<v.size();i++){b-=v[i];if(a==b)return i;a+=v[i];}return -1;",
"std::vector<int> a;for(int x:v)if(x!=k)a.push_back(x);for(int i=0;i<a.size();i++)if(a[i]!=a[a.size()-1-i])return 0;return 1;",
"int a=0,b=0;for(int x:v){a=std::max(0,a+x);b=std::max(b,a);}return b;",
"int a=-99,b=-99;for(int x:v){if(x>a){b=a;a=x;}else if(x!=a&&x>b)b=x;}return b==-99?k:b;",
"int c=0;for(int x:v)c+=std::count(v.begin(),v.end(),x)==1;return c;",
"for(int i=0;i<v.size();i++){k+=v[i];if(k<0)return i;}return -1;",
"int c=0,p=0;for(int x:v)if(x){c+=p*x<0;p=x;}return c;",
"int s=0;for(int x:v)s+=(x-k)*(x-k);return s;",
"int c=0,m=-10;for(int x:v)if(x>m){c++;m=x;}return c;",
"for(int i=0;i<v.size();i++)for(int j=0;j<i;j++)if(v[i]==v[j]&&i-j<=std::abs(k))return 1;return 0;",
"int s=0,c=0;for(int x:v){s+=x;c+=k?s%k==0:s==0;}return c;",
"int low=10,b=0;for(int x:v){low=std::min(low,x);b=std::max(b,x-low);}return b;",
"for(int i=0;i<v.size();i++)if(std::count(v.begin(),v.end(),v[i])==2)return i;return -1;",
"for(int i=-1;i<(int)v.size();i++){int m=-10;bool ok=true;for(int j=0;j<v.size();j++)if(j!=i){if(v[j]<m)ok=false;m=v[j];}if(ok)return 1;}return 0;",
"int m=-10,s=0;for(int x:v){m=std::max(m,x);s+=m-x;}return s;",
"if(k<=0)return 0;int s=0;for(int j=k;j<=v.size();j++)s+=*std::max_element(v.begin()+j-k,v.begin()+j);return s;",
"int c=0;for(int a=0;a<v.size();a++)for(int b=0;b<a;b++)for(int d=0;d<b;d++)c+=v[d]<v[b]&&v[b]<v[a];return c;",
"int x=1;while(std::count(v.begin(),v.end(),x))x++;return x;",
"if(k<0||k>v.size())return 0;int c=0;for(int x=-9;x<=9;x++)if(std::count(v.begin(),v.begin()+k,x)&&std::count(v.begin()+k,v.end(),x))c++;return c;",
"int s=0;for(int i=0;i<v.size();i++)if((v[i]-i)%2==0)s+=v[i];return s;",
"int c=0;for(int i=1;i+1<v.size();i++)c+=v[i]>v[i-1]&&v[i]>v[i+1];return c;",
"int a=0,b=0,p=99;for(int x:v){a=x==p?a+1:1;p=x;b=std::max(a,b);}return b;",
"if(k<=0)return 0;for(int i=0;i<v.size();i++){k-=v[i];if(k<=0)return i+1;}return -1;",
"if(v.size()<2)return k;int p=-100;for(int i=0;i<v.size();i++)for(int j=0;j<i;j++)p=std::max(p,v[i]*v[j]);return p;",
"int c=0;for(int i=0;i<v.size();i++)for(int j=0;j<i;j++)c+=v[i]<v[j];return c;"]


def controls():
    old.tools()
    tasks=sorted((t for t in exp.tasks() if not t["variant"]),key=lambda t:t["group"])
    tests=[(t,t["signature"]+"{"+body+"}","pass") for t,body in zip(tasks,BODIES,strict=True)]
    for t in (tasks[0],tasks[-1]):
        tests.append((t,t["signature"]+"{return 0;}","wrong_or_crash"))
    with ThreadPoolExecutor(4) as pool:
        statuses=list(pool.map(lambda x:execute(x[0],x[1]),tests))
    failures=[(t["group"],want,s) for (t,_,want),s in zip(tests,statuses) if s!=want]
    require(not failures,str(failures))
    print("PASS 56 independent C++ reference bodies, two negative controls",flush=True)


def sign_p(w,l):
    return sum(math.comb(w+l,j) for j in range(w,w+l+1))/2**(w+l)


def sensitivity(p_win,p_loss,n=56):
    """Exact multinomial power for the grouped sign test alone, not all gates."""
    return sum(math.comb(n,w)*math.comb(n-w,l)*p_win**w*p_loss**l*(1-p_win-p_loss)**(n-w-l)
               for w in range(n+1) for l in range(n+1-w) if sign_p(w,l)<=.05)


def validate(info):
    current=json.loads(json.dumps(exp.contract()))
    require(current["files"]==FILES and info["contract"]==current and info["complete"] is True and
            info["quantized_tensors"]==252,"protocol mismatch")
    raw=base64.b64decode(info["cart_b64"],validate=True)
    require(len(raw)==info["bytes"]==127408 and raw[:8]==b"SOMA4BC1" and
            digest(raw)==info["sha256"] and zlib.crc32(raw[:-4])==info["crc32"]==struct.unpack("<I",raw[-4:])[0],
            "cart identity")
    require(struct.unpack_from("<I",raw,8)==(18,),"projection count")
    cursor=12
    for layer in exp.prior.LAYERS:
        for name in sorted(exp.prior.PROJ_IDS):
            rows=256 if name=="v_proj" else 2048
            require(struct.unpack_from("<HBBIII",raw,cursor)==(layer,exp.prior.PROJ_IDS[name],0,rows,2048,4),
                    "cart shape")
            cursor+=16
            for width in (rows,2048):
                for j in range(4):
                    lo,step=struct.unpack_from("<ff",raw,cursor)
                    require(math.isfinite(lo) and 0<step<math.inf,"quant scale")
                    cursor+=8
                cursor+=2*width
    require(cursor==len(raw)-4,"unparsed cart data")
    require(0<info["basis_s"]<=info["fit_s"]<info["elapsed_s"] and len(info["loss"])==60
            and all(0<=v<math.inf for v in info["loss"]),"training record")
    for arm in exp.ARMS:
        for name,texts in (("rust",exp.prior.HELD_OUT_DOMAINS),("fresh",exp.prior.FRESH)):
            domain=info["drift"][arm][name]
            losses=domain["losses"]
            require(losses.keys()==texts.keys() and all(0<v<100 for v in losses.values()) and
                    math.isclose(math.exp(sum(losses.values())/len(losses)),domain["ppl"],rel_tol=1e-12),"PPL")
    stops=info["stops"]
    require(stops and len(info["batches"])==28 and len(info["rows"])==224,"batch coverage")
    times=Counter()
    records={}
    index=0
    cases=exp.tasks()
    for offset in range(0,112,8):
        for arm in exp.ARMS if offset//8%2==0 else exp.ARMS[::-1]:
            batch=info["batches"][index]
            rows=info["rows"][8*index:8*index+8]
            index+=1
            require(batch["offset"]==offset and batch["arm"]==arm and
                    batch["steps"]==max(len(r["tokens"]) for r in rows) and 0<batch["seconds"]<3600,"batch")
            times[arm]+=batch["seconds"]
            for t,r in zip(cases[offset:offset+8],rows,strict=True):
                prompt=("<|im_start|>system\n"+exp.prior.STRONG+"<|im_end|>\n<|im_start|>user\n"+
                        t["user"]+"<|im_end|>\n<|im_start|>assistant\n")
                ids=r["tokens"]
                require(r["arm"]==arm and t["id"]==r["id"] and prompt==r["prompt"] and
                        0<len(ids)<=exp.prior.CAP and r["input_ids"] and
                        all(type(x) is int and 0<=x<152064 for x in ids+r["input_ids"]) and
                        not set(ids[:-1]).intersection(stops) and r["truncated"] is (ids[-1] not in stops)
                        and (not r["truncated"] or len(ids)==exp.prior.CAP) and
                        len(r["text"])<=12000 and digest(r["text"].encode())==r["sha256"] and
                        records.setdefault(t["id"],r["input_ids"])==r["input_ids"],"prompt, tokens or text")
    require(sum(times.values())+info["fit_s"]<=info["elapsed_s"],"elapsed time")
    return dict(times)


def paired(rows,metric):
    by={(r["id"],r["arm"]):int(r[metric]) for r in rows}
    groups=[0]*56
    gains=[]
    losses=[]
    for t in exp.tasks():
        k=t["id"]
        d=by[k,"format"]-by[k,"stock"]
        groups[t["group"]]+=d
        if d>0:gains.append(k)
        if d<0:losses.append(k)
    w=sum(d>0 for d in groups)
    l=sum(d<0 for d in groups)
    return dict(delta=sum(groups),gains=gains,losses=losses,group_delta=groups,wins=w,loss=l,
                tied=56-w-l,p_one_sided=sign_p(w,l))


def summarize(info,rows,times):
    fields=("raw_compile","strict","fence_only","clean_compile","normalized")
    counts={}
    for a in exp.ARMS:
        part=[r for r in rows if r["arm"]==a]
        counts[a]={m:sum(r[m] for r in part) for m in fields}
        counts[a].update(reason=dict(Counter(r["reason"] for r in part)),fences=sum(r["fenced"] for r in part),
                         cleanups=sum(r["cleaned"] for r in part),seconds=times[a],
                         tokens=sum(len(r["tokens"]) for r in info["rows"] if r["arm"]==a))
    pairs={k:paired(rows,k) for k in fields}
    # Descriptive only: conditioning on both compiling selects on outcomes.
    by={(r["id"],r["arm"]):r for r in rows}
    reasons=Counter()
    for t in exp.tasks():
        s,f=(by[t["id"],a] for a in exp.ARMS)
        key="both_compiled" if s["clean_compile"] and f["clean_compile"] else "not_both_compiled"
        outcome="win" if f["normalized"]>s["normalized"] else "loss" if s["normalized"]>f["normalized"] else "tie"
        reasons[key+"_"+outcome]+=1
    main=pairs["normalized"]
    costs=exp.GATE
    pct={k:100*(d["ppl"]/info["drift"]["stock"][k]["ppl"]-1) for k,d in info["drift"]["format"].items()}
    ratio=times["format"]/times["stock"]
    total=(times["format"]+info["fit_s"])/times["stock"]
    gates=dict(normalized=main["delta"]>=12 and main["p_one_sided"]<=.05,
               raw=pairs["strict"]["delta"]>=0,drift=max(map(abs,pct.values()))<=costs["max_abs_drift_pct"],
               size=info["bytes"]<=costs["max_bytes"],fit=info["fit_s"]<=costs["max_fit_s"],
               generation=ratio<=costs["max_gen_ratio"],amortized=total<=costs["max_amortized_ratio"])
    return dict(counts=counts,paired=pairs,descriptive_compile_strata=dict(reasons),drift_pct=pct,bytes=info["bytes"],fit_s=info["fit_s"],
                generation_ratio=ratio,amortized_ratio=total,gates=gates,confirmed=all(gates.values()),
                power_sign_test_only={f"win={w},loss={l}":sensitivity(w,l) for w,l in ((7/24,1/24),(.20,.08))})


def score(path):
    raw=path.read_bytes()
    info=json.loads(raw)
    times=validate(info)
    receipt=json.loads(path.with_name("receipt.json").read_bytes())
    job=json.loads(path.with_name("job.json").read_bytes())
    require(job["hashes"]==FILES and receipt["job"]==job["id"]==path.parent.name and
            job["argv"]==["experiment_mb120_r004_format.py","--seed","120003","--out","result.json"] and
            receipt["code"]==0 and receipt["complete"] is True and receipt["output_hashes"][path.name]==digest(raw),
            "archive identity")
    start=time.perf_counter()
    controls()
    lookup={t["id"]:t for t in exp.tasks()}
    requests={}
    rows=[]
    for r in info["rows"]:
        task=lookup[r["id"]]
        code,fenced=old.normalized(r["text"])
        clean=cleanup(code)
        rows.append(dict(id=r["id"],arm=r["arm"],group=task["group"],variant=task["variant"],
                         fenced=fenced,cleaned=clean!=code,legacy_allowed=allowed(task,code),
                         normalized_sha256=digest(clean.encode()),truncated=r["truncated"]))
        if not r["truncated"]:
            requests[r["id"],clean]=None
    with ThreadPoolExecutor(4) as pool:
        statuses=dict(zip(requests,pool.map(lambda x:execute(lookup[x[0]],x[1]),requests)))
    for r,q in zip(rows,info["rows"],strict=True):
        code=cleanup(old.normalized(q["text"])[0])
        reason="truncated" if r["truncated"] else statuses[r["id"],code]
        compiled=reason in ("pass","wrong_or_crash","timeout")
        passed=reason=="pass"
        exact=r["legacy_allowed"] and not r["cleaned"] and not r["fenced"]
        r.update(reason=reason,raw_compile=exact and compiled,strict=exact and passed,
                 fence_only=passed and r["legacy_allowed"] and not r["cleaned"],clean_compile=compiled,
                 normalized=passed)
    report=dict(job=job["id"],input_sha256=digest(raw),verifier_sha256=digest(Path(__file__).read_bytes()),
                sandbox_sha256=digest(Path(old.__file__).read_bytes()),rows=rows,
                summary=summarize(info,rows,times),policy=exp.GATE,elapsed_local_s=time.perf_counter()-start,
                limitations="Pure exact-signature subset only. Unsupported and truncated answers fail. "
                "Gate includes changes in compilability and protocol compliance after allowed cleanup. "
                "Generated IDs, elapsed times and losses are recorded observations, not independently replayed.")
    print(json.dumps(report["summary"]["counts"]),report["summary"]["gates"],flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    report=score(opts.result)
    with opts.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
