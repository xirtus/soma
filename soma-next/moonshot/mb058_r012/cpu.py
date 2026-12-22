"""Public-only retrieval. Execute only locally authored static SELECTs on an ephemeral fixture."""
import json,re,math,sqlite3
from collections import Counter
from functools import lru_cache

def execute(schema,data,sql):
    if len(sql)!=8 or not all(re.match(r"^(SELECT |WITH )",x) and ";" not in x for x in sql):raise ValueError("static SQL")
    db=sqlite3.connect(":memory:")
    try:
        for table,names in schema.items():
            if not all(t.isalpha() for t in [table,*names.split()]):raise ValueError("schema")
            db.execute("CREATE TABLE "+table+"("+",".join(k+" INTEGER" for k in names.split())+")")
            db.executemany("INSERT INTO "+table+" VALUES ("+",".join("?" for _ in names.split())+")",data[table])
        db.execute("PRAGMA query_only=ON")
        out=[]
        for query in sql:
            rows=db.execute(query).fetchall()
            if len(rows)!=1 or len(rows[0])!=1 or type(rows[0][0])!=int:raise ValueError("scalar")
            out.append(rows[0][0])
        return out
    finally:db.close()

def tokens(x):
    return re.findall("[a-z0-9]+",x.lower())

def bm25(docs,q):
    freq=[Counter(x) for x in docs]
    avg=sum(map(len,docs))/len(docs)
    return [sum(math.log(9/(.5+sum(t in other for other in freq)))*f[t]*2.2/
                 (f[t]+1.2*(.25+.75*len(doc)/max(avg,1))) for t in set(q)) for doc,f in zip(docs,freq)]

def tri(t):
    return Counter(t[i:i+3] for i in range(len(t)-2))
def cosine(a,b):
    return sum(a[k]*v for k,v in b.items())/max(1,math.sqrt(sum(t*t for t in a.values())*sum(t*t for t in b.values())))

def norm(s):
    # Operator synonyms apply to the entire panel. No candidate index or family input.
    s=s.lower()
    for pattern,word in (
        (r"at least|no fewer than|or more|>="," atleast "), (r"<="," atmost "),
        (r"<>|different from|other than"," unequal "), (r"above|exceeds?|higher|increase|warm up|rise|>"," greater "),
        (r"below|under|lower|decrease|cool down|fall|<"," less "),
        (r"exactly|equal|same|matches|agree|="," equal "),
        (r"no |none |never |without |not "," not "), (r"unknown|absent|missing|blanks?|lack"," null "),
        (r"average|mean"," avg "), (r"total|together"," sum "),
        (r"how many|number of"," count "), (r"earliest|first|smallest|minimum"," min "),
        (r"latest|last|highest|largest|maximum|currently"," max "), (r"unique|different"," distinct "),
        (r"starting|start\b"," origin "), (r"final|finish"," destination "),
        (r"one\b"," 1 "), (r"two\b"," 2 "), (r"three\b"," 3 "), (r"zero"," 0 "),
        (r"overdue"," late "), (r"published"," live "), (r"borrower|cardholder"," reader "),
        (r"degrees|temperature"," temp "), (r"measurement"," reading ")):
        s=re.sub(pattern,word,s)
    return [x[:-3]+"y" if x.endswith("ies") else x[:-1] if x.endswith("s") and len(x)>3 else x for x in tokens(s)]

def features(s):
    terms=norm(s)
    return terms+[a+"_"+b for a,b in zip(terms,terms[1:])]

def score(source,query):
    h,tail=source.split("\nReports\n")
    schema=json.loads(h.split("\nSchema\n")[1])
    statements=[x[3:] for x in tail.splitlines()]
    ticket,db=query.split("\nExample\n")
    data,answer=db.split("\nResult ")
    y=execute(schema,json.loads(data),statements)
    allowed=[i for i,v in enumerate(y) if v==int(answer)]
    if not 2<=len(allowed)<=4:raise ValueError("illustration not ambiguous")
    scores={"literal":bm25(list(map(tokens,statements)),tokens(ticket)),
            "operations":bm25(list(map(features,statements)),features(ticket)),
            "character":[cosine(tri(t.lower()),tri(ticket.lower())) for t in statements]}
    def rank(vals,i):
        return sum(vals[j]>vals[i] for j in allowed)+.5*sum(vals[j]==vals[i] for j in allowed)
    scores["fusion"]=[sum((2 if k=="operations" else 1)/(1+rank(z,i)) for k,z in scores.items()) for i in range(8)]
    return dict(allowed=allowed,answers=y,decisions={k:max(allowed,key=lambda j:z[j]) for k,z in scores.items()})
