"""Offline source definitions and signature witnesses. No execution of model output."""
import inspect,itertools,random,re,math,statistics
from collections import Counter
import sources as src
import worker as w

LABELS="ABCDEFGH"
ASK={
"cuts":("Nonempty lists of small integers.",
"How many transitions go uphill?|How often do consecutive observations tie?|Accumulate all gains, ignoring drops.|How much height is lost across the descent segments combined?|Count the downward steps.|Find the biggest absolute change over one step.|What is the overall distance traveled including every reversal?|Count boundaries where the reading changes."),
"bins":("Nonempty lists of small integers.",
"What is the largest multiplicity?|How many different keys occurred just once?|Report the number of different labels.|How many entries would be removed by deduplication?|Count unordered pairs of positions sharing a label.|Count different labels with at least two occurrences.|How many labels tie for most common?|How many keys appear an odd number of times?"),
"words":("Nonempty space-separated ASCII alphanumeric tokens.",
"How wide is the longest token?|How many different tokens survive case folding?|Count words beginning with a capital letter.|Count tokens containing a capital and no lowercase letters.|How many tokens consist entirely of letters?|Find the number of tokens containing at least one numeral.|Count tokens of length one.|Find the combined length of all tokens excluding spaces."),
"mask":("Positive binary integers with no leading zeros.",
"Count the set bits.|Find the length of the binary representation.|How many ones are at the low end before the first zero?|Find the number of trailing zero bits.|Count overlapping adjacent pairs of ones.|How many separate blocks of ones are present?|Count ones at even positions numbered from zero at the least significant bit.|Count unset bits below the most significant one."),
"grid":("Square binary matrices.",
"Count ones along the main diagonal.|Count ones on the diagonal from top right to bottom left.|Which row has the most ones? Return its count.|Return the largest number of ones in any column.|Count rows with at least one set cell.|Count columns filled entirely with ones.|Count ones strictly below the main diagonal.|Count ones strictly above the main diagonal."),
"runs":("Lists of zeros and ones.",
"Find the length of the initial run of ones.|How many ones terminate the list consecutively?|Find the longest uninterrupted block of ones.|Find the longest uninterrupted block of zeros.|Count separate runs of ones.|How many distinct blocks of consecutive zeros occur?|Count all nonempty contiguous slices containing only ones, including overlaps.|Count isolated zeros bordered immediately by ones on both sides."),
"decimal":("Strictly positive base-ten integers.",
"Find the sum of the digits.|Multiply all digits together.|Find the largest digit.|Find the smallest digit.|How many digits are at least five?|Add just the odd digits.|Add every other digit starting with the units place.|Count occurrences of the digit zero."),
"balance":("Strings of plus and minus signs, standing for unit credits and debits starting at zero.",
"Return the final balance.|What is the highest balance reached, including the start?|Find the magnitude of the worst deficit, or zero if never negative.|Count returns to zero after posting entries.|How many postings end below zero?|Sum all balances seen just after each posting.|Find the final amount when debits are skipped at zero.|Count credits immediately followed by a debit.")}
def reference(k,x):
    if k=="cuts":
        d=[b-a for a,b in itertools.pairwise(x)]
        return [sum(z>0 for z in d),d.count(0),sum(z for z in d if z>0),-sum(z for z in d if z<0),
                sum(z<0 for z in d),max(map(abs,d),default=0),sum(map(abs,d)),len(d)-d.count(0)]
    if k=="bins":
        f=list(Counter(x).values())
        return [max(f),f.count(1),len(f),len(x)-len(f),sum(math.comb(n,2) for n in f),
                len(f)-f.count(1),f.count(max(f)),sum(n%2 for n in f)]
    if k=="words":
        t=x.split(" ")
        return [max(map(len,t)),len(set(x.lower().split())),sum(bool(re.match("[A-Z]",a)) for a in t),
                sum(bool(re.search("[A-Z]",a)) and not re.search("[a-z]",a) for a in t),
                sum(not re.search("[0-9]",a) for a in t),sum(bool(re.search("[0-9]",a)) for a in t),
                sum(len(a)==1 for a in t),len(x.replace(" ",""))]
    if k=="mask":
        t=f"{x:b}"
        return [t.count("1"),len(t),len(t)-len(t.rstrip("1")),len(t)-len(t.rstrip("0")),
                len(re.findall("(?=11)",t)),len(re.findall("1+",t)),t[::-2].count("1"),t.count("0")]
    if k=="grid":
        n=len(x)
        ones=[(i,j) for i,row in enumerate(x) for j,c in enumerate(row) if c]
        a,b=([sum(t[u]==j for t in ones) for j in range(n)] for u in (0,1))
        return [sum(i==j for i,j in ones),sum(i+j==n-1 for i,j in ones),max(a),max(b),
                n-a.count(0),b.count(n),sum(i>j for i,j in ones),sum(i<j for i,j in ones)]
    if k=="runs":
        t="".join(map(str,x))
        r=re.findall("1+",t)
        return [len(t)-len(t.lstrip("1")),len(t)-len(t.rstrip("1")),max(map(len,r),default=0),
                max(map(len,t.split("1"))),len(r),len(re.findall("0+",t)),
                sum(math.comb(len(a)+1,2) for a in r),len(re.findall("(?=101)",t))]
    if k=="decimal":
        d=list(map(int,str(x)))
        return [sum(d),math.prod(d),max(d),min(d),sum(i>=5 for i in d),sum(i for i in d if i%2),sum(d[::-2]),d.count(0)]
    if k=="balance":
        t=[x[:i].count("+")*2-i for i in range(len(x)+1)]
        return [t[-1],max(t),-min(t),t.count(0)-1,sum(y<0 for y in t),sum(t),t[-1]-min(t),x.count("+-")]
    raise KeyError(k)


def sample(k,rng):
    def ints(n,b):return [rng.randrange(b) for _ in range(n)]
    n=rng.randint(4,10)
    if k=="grid":
        m=rng.randint(2,4)
        return [ints(m,2) for i in range(m)]
    if k=="words":return " ".join(rng.choices("AAA A 9 b2 road Road 17 BBC BBC8 Ma x 0z a".split(),k=rng.randint(1,7)))
    if k=="balance":return "".join(rng.choices("+-",k=n))
    if k=="mask":return rng.randint(1,rng.choice([31,4095]))
    if k=="decimal":return rng.randint(1,9999)
    return ints(n,2 if k=="runs" else 5)


def bm25(texts,q,allowed):
    def words(x):return Counter(re.findall("[a-z0-9]+",x.lower()))
    rows=list(map(words,texts))
    mean=statistics.mean(sum(d.values()) for d in rows)
    def score(j):
        d=rows[j]
        return sum(math.log(9/(.5+sum(t in a for a in rows)))*d[t]*2.2/(d[t]+1.2*(.25+.75*sum(d.values())/mean))
                   for t in words(q))
    return max(allowed,key=score)


def build():
    modules=[]
    hidden=[]
    for k,(domain,questions) in ASK.items():
        rng=random.Random(f"{w.SEED}/{k}")
        funcs=[getattr(src,k+"_"+c) for c in "abcdefgh"]
        rng.shuffle(funcs)
        order=[ord(f.__name__[-1])-97 for f in funcs]
        bodies=[inspect.getsource(f).replace(f.__name__,c) for c,f in zip(LABELS,funcs)]
        cases=[]
        signatures=set()
        for _ in range(512):
            x=sample(k,rng)
            ref=reference(k,x)
            observed=[f(x) for f in funcs]
            w.check([ref[i] for i in order]==observed,"source vs oracle "+k)
            cases.append((x,observed))
        signatures={tuple(vals[i] for _,vals in cases[256:]) for i in range(8)}
        w.check(len(signatures)==8,"incomplete signatures")
        idx=list(range(8))
        rng.shuffle(idx)
        tests=[]
        oracle=[]
        seen=set()
        for i in idx:
            available=[(x,v) for x,v in cases[:256] if str(x) not in seen and 2<=v.count(v[i])<=4]
            if not available:raise ValueError((k,i,funcs[i]))
            x,v=min(available,key=lambda a:abs(a[1].count(a[1][i])-3))
            seen.add(str(x))
            q=questions.split("|")[order[i]]
            tests.append(f"{q} Observed input {x!r} gives {v[i]}.")
            oracle.append(dict(gold=i,x=x,y=v[i],q=q))
        modules.append(dict(source=domain+"\n\n"+"\n".join(bodies),queries=tests))
        hidden.append((k,funcs,bodies,oracle))
    return modules,hidden


def baseline(hidden):
    results=[]
    for k,funcs,bodies,oracle in hidden:
        for t in oracle:
            eligible=[j for j,f in enumerate(funcs) if f(t["x"])==t["y"]]
            results.append(dict(module=k,gold=t["gold"],eligible=eligible,
                    lexical=bm25(bodies,t["q"],range(8)),execution=bm25(bodies,t["q"],eligible)))
    return results
