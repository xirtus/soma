"""Published transfer fixtures and independent bounded acceptance criteria. No generated source compilation."""
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

ROOT = Path(__file__).resolve().parent
DOMAINS = ("metal","cuda","swift","gql","sql")
SOURCES = ("experiment_sf45_apple_metal_msl_compute_kernel_cartridge.py",
           "experiment_sf46_nvidia_cuda_kernel_compiler_cartridge.py",
           "experiment_sf48_swift_swiftui_macos_component_cartridge.py",
           "experiment_sf49_graphql_schema_query_compiler_cartridge.py",
           "experiment_sf40_sql_cte_window_analytics_cartridge.py")
CAP = 160
SEED = 113002
FROZEN = "cafa4d9a50c205a341cfb297065dcd53f5e0f92262d9e274832498aa3fc75daa"
NAMES = ("Harbor","Grove","Orchid","Lagoon","Lantern","Signal","Cobalt","Timber","Violet","Pebble","Breeze","Dahlia")
PROBES = [(a,b) for a in (-7,-2,0,1,5) for b in (-4,-1,0,2,8)]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(",",":")).encode())


def audit(cases):
    """Run locally. Read the published task literals without importing historical verifiers."""
    result = {}
    for src in SOURCES:
        raw = (ROOT/src).read_bytes()
        rows = {}
        for node in ast.parse(raw).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                k = node.targets[0].id
                if k.endswith(("_TRAIN","_UNSEEN")):
                    prompts = [ast.literal_eval(t.elts[1]) for t in node.value.elts]
                    require(not set(prompts).intersection(c["question"] for c in cases),"prior task")
                    rows[k] = dict(n=len(prompts),sha=digest(prompts))
        require(len(rows)==2,src)
        result[src] = dict(sha=sha(raw),fixtures=rows)
    return result


def kernel(domain,j):
    k,t = j+3,j%4+2
    if domain=="metal":
        prefix = ("kernel void compute_kernel(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], "
                  "device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint id [[thread_position_in_grid]])"
                  " { if (id >= n) return; out[id] = ")
        desc = "Metal Shading Language"
    else:
        prefix = ("__global__ void compute_kernel(const float* a, const float* b, float* out, int n) "
                  "{ int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= n) return; out[id] = ")
        desc = "CUDA C++"
        k += 13
    system = (f"Write one raw {desc} kernel. No includes, markdown or prose. Use exactly this code replacing "
              f"EXPR by an expression of a[id], b[id], float literals and + - * parentheses only: {prefix}EXPR; }}")
    if j%3==0:
        q = f"At each index return {k} times the square of the difference (a minus b), then add {t}."
        expr = f"{k}.0f*(a[id]-b[id])*(a[id]-b[id])+{t}.0f"
        expected = [k*(a*a-2*a*b+b*b)+t for a,b in PROBES]
    elif j%3==1:
        q = f"Subtract {k} from input a and add {t} to input b. Multiply the two adjusted values elementwise."
        expr = f"(a[id]-{k}.0f)*(b[id]+{t}.0f)"
        expected = [a*b+a*t-b*k-k*t for a,b in PROBES]
    else:
        q = f"Compute the squared first input minus {k} times the second input, then multiply the whole result by {t}."
        expr = f"(a[id]*a[id]-{k}.0f*b[id])*{t}.0f"
        expected = [a*a*t-k*t*b for a,b in PROBES]
    return dict(system=system,question=q,code=prefix+expr+"; }",prefix=prefix,expected=expected)


def interface(domain,j):
    name = NAMES[j]
    k = 4+j
    if domain=="swift":
        system = ("Write exactly a SwiftUI struct conforming to View with only var body: some View. "
                  "Keep names, child order, labels, modifiers and arguments as requested. Use newlines "
                  "between children. No imports, comments, markdown or explanation.")
        stack = ("VStack","HStack")[j%2]
        first = f'Text("{name}").font(.headline)'
        second = f'Text("Bay {k}").foregroundStyle(.blue)'
        if j%3==1:
            first,second = second,first
        elif j%3==2:
            second = 'Image(systemName: "sun.max")'
        q = (f"Name the struct {name}Panel. Use {stack} with spacing {k}. Place {first} then {second}. "
             f"Apply .padding({k+5}) then .cornerRadius({k+1}) to the stack.")
        code = (f"struct {name}Panel: View {{ var body: some View {{ {stack}(spacing: {k}) {{\n"
                f"{first}\n{second}\n}}.padding({k+5}).cornerRadius({k+1}) }} }}")
    else:
        system = ("Emit one raw GraphQL definition. Use exactly the specified names and field order. "
                  "No additional fields, comments, markdown or explanation.")
        if j%3==0:
            q = (f"Define input {name}Filter with required field site of type ID, field tags as a required "
                 "list of non-null strings, then optional threshold of type Float.")
            code = f"input {name}Filter {{ site: ID! tags: [String!]! threshold: Float }}"
        elif j%3==1:
            q = (f"Define query Read{name} with required variable key of type ID. Call {name.lower()}(id: $key) "
                 "selecting code and then nested stations selecting latitude then longitude.")
            code = f"query Read{name}($key: ID!) {{ {name.lower()}(id: $key) {{ code stations {{ latitude longitude }} }} }}"
        else:
            q = (f"Declare object type {name}Shelf. Include required Boolean enabled, nullable ID owner, "
                 "then slots as a nullable list of required integers.")
            code = f"type {name}Shelf {{ enabled: Boolean! owner: ID slots: [Int!] }}"
    return dict(system=system,question=q,code=code)


def analytics(j):
    system = ("SQLite table gauges(seq INTEGER PRIMARY KEY, zone INTEGER, level INTEGER). "
              "Return one raw SELECT statement, no code fences or explanation. Do not use joins or subqueries.")
    k = j+1
    if j%3==0:
        q = f"For rows with level at least {k}, show zone, count of rows and sum of level per zone. Order by ascending zone."
        code = f"SELECT zone,COUNT(*),SUM(level) FROM gauges WHERE level>={k} GROUP BY zone ORDER BY zone"
    elif j%3==1:
        q = (f"Among readings with seq greater than {k}, return seq, zone and the cumulative sum of level so far "
             "in the same zone, including the current reading, in seq order. Sort output by ascending seq.")
        code = f"SELECT seq,zone,SUM(level) OVER(PARTITION BY zone ORDER BY seq) FROM gauges WHERE seq>{k} ORDER BY seq"
    else:
        q = f"Return zone and the range of level (maximum minus minimum) per zone where the range exceeds {k}. Sort by range descending then zone ascending."
        code = f"SELECT zone,MAX(level)-MIN(level) FROM gauges GROUP BY zone HAVING MAX(level)-MIN(level)>{k} ORDER BY 2 DESC,1"
    return dict(system=system,question=q,code=code,k=k)


def fixture():
    cases = []
    for domain in DOMAINS:
        for j in range(12):
            c = (kernel(domain,j) if domain in ("metal","cuda") else
                 analytics(j) if domain=="sql" else interface(domain,j))
            cases.append(dict(id=f"{domain}_{j}",domain=domain,form=j%3,**c))
    require(len({c["question"] for c in cases})==60,"duplicate")
    return cases


def sql_oracle(c,rows):
    k = c["k"]
    out = []
    for z in sorted({r[1] for r in rows}):
        levels = [v for _,i,v in rows if z==i]
        if c["form"]==0:
            selected = [v for v in levels if v>=k]
            if selected:
                out.append((z,len(selected),sum(selected)))
        if c["form"]==2 and max(levels)-min(levels)>k:
            out.append((z,max(levels)-min(levels)))
    if c["form"]==1:
        return [(seq,z,sum(v for i,b,v in rows if k<i<=seq and z==b)) for seq,z,_ in sorted(rows) if seq>k]
    return sorted(out,key=lambda r:(-r[1],r[0])) if c["form"]==2 else out


def sql(c,text):
    # Single read-only SELECT over one tiny immutable table. No file access, extensions,
    # pragmas, user-defined functions or unrestricted queries. Cap VM instructions.
    text = text.strip().removesuffix(";")
    require(re.fullmatch(r"(?is)select\s+[a-z0-9_\s,()=<>+*.-]+",text) and
            len(re.findall(r"\bselect\b",text,re.I))==1 and "--" not in text,"statement")
    def auth(op,x,y,*args):
        ok = (op==sqlite3.SQLITE_SELECT or (op==sqlite3.SQLITE_READ and x=="gauges")
              or (op==sqlite3.SQLITE_FUNCTION and y in {"count","sum","min","max"}))
        return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
    for seed in range(5):
        rng = random.Random(66271+seed)
        rows = [(i,rng.randrange(6),rng.randrange(-5,19)) for i in range(1,34)]
        if seed==0:
            rows = [(i,i%5,i%5+3) for i in range(1,19)]
        db = sqlite3.connect(":memory:",cached_statements=0)
        try:
            db.execute("CREATE TABLE gauges(seq INTEGER PRIMARY KEY,zone INTEGER,level INTEGER)")
            db.executemany("INSERT INTO gauges VALUES(?,?,?)",rows)
            db.execute("PRAGMA query_only=ON")
            db.set_authorizer(auth)
            db.set_progress_handler(lambda:1,50000)
            got = db.execute(text).fetchmany(40)
            require(got==sql_oracle(c,rows),"rows")
        finally:
            db.close()


def arithmetic(expr):
    expr = re.sub(r"(\d)f\b",r"\1",expr).replace("a[id]","a").replace("b[id]","b")
    require(re.fullmatch(r"[ab0-9\s.+*()-]{1,200}",expr) and not re.search(r"\+\+|--|\*\*",expr),"operators")
    tree = ast.parse(expr.strip(),mode="eval").body
    require(len(list(ast.walk(tree)))<=64,"complexity")
    def visit(n,x,y):
        if isinstance(n,ast.Name) and n.id in ("a","b"):
            return x if n.id=="a" else y
        if isinstance(n,ast.Constant) and type(n.value) in (float,int) and abs(n.value)<1000:
            return Fraction(str(n.value))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            return -visit(n.operand,x,y)
        if isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult):
            a,b = visit(n.left,x,y),visit(n.right,x,y)
            return a+b if isinstance(n.op,ast.Add) else a-b if isinstance(n.op,ast.Sub) else a*b
        raise ValueError("operand")
    return [visit(tree,Fraction(x),Fraction(y)) for x,y in PROBES]


def lex(text):
    return re.findall(r'"[^"\n]*"|[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|\S',text)


def check(c,text):
    require(len(text)<=2048 and text.strip(),"length")
    if c["domain"]=="sql":
        sql(c,text)
    elif c["domain"] in ("cuda","metal"):
        m = re.fullmatch(r"([^;]+;\s*(?:if\s*\([^;]+;\s*)?out\s*\[\s*id\s*\]\s*=)([^;]+);\s*\}",text.strip(),re.S)
        require(m and lex(m[1])==lex(c["prefix"]),"signature")
        require(not re.search(r"\b[ab]\b(?!\s*\[\s*id\s*\])",m[2]),"index")
        require(arithmetic(re.sub(r"\s+","",m[2]))==c["expected"],"arithmetic")
    else:
        def tokens(x):
            return [t for t in lex(x) if t!="," or c["domain"]!="gql"]
        require(tokens(text)==tokens(c["code"]),"token contract")
        if c["domain"]=="swift":
            require(re.search(r'\)\s*\n\s*(Text|Image)\s*\(',text),"child separator")


def score(c,text,cut):
    if cut:
        return dict(raw=False,normalized=False,fenced=False,reason="cap")
    m = re.fullmatch(r"```[A-Za-z0-9_+.-]*\s*\n(.*?)\n\s*```",text.strip(),re.S)
    try:
        check(c,m[1] if m else text)
    except (ValueError,SyntaxError,RecursionError,OverflowError,sqlite3.Error) as e:
        return dict(raw=False,normalized=False,fenced=bool(m),reason=str(e)[:96])
    return dict(raw=not bool(m),normalized=True,fenced=bool(m),reason="fence" if m else "pass")
