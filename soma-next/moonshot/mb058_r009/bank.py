"""Offline source definitions and signature witnesses. No execution of model output."""
import inspect,itertools,random,re,math,statistics
from collections import Counter
import sources as src
import worker as w

LABELS="ABCDEFGH"
ASK={
"depot":("An empty warehouse holds five units. Positive entries deliver, negatives withdraw. Clip each transaction to capacity and available stock.",
"How many units remain?|How many incoming units were turned away?|How much withdrawal demand went unmet?|How many updates ended full?|How many updates ended empty?|How many units were actually withdrawn?|How many incoming units were accepted?|How many transactions were clipped?"),
"arcs":("A nonempty list of distinct directed edges. Self loops allowed.",
"Count vertices that appear at either endpoint.|Count vertices with outgoing edges.|How many vertices receive but never send?|Count vertices that send but never receive.|How many self loops are present?|How many edges remain if direction is forgotten and duplicates removed?|Count unordered pairs of different vertices with links in both directions.|What is the largest indegree?"),
"stroll":("Start at the origin. Each character moves one step north, east, south or west.",
"Find final distance by city blocks.|How many king moves back to the origin from the final point?|What was the greatest Manhattan distance reached?|Count visits back to the origin after leaving.|Count distinct positions including the start.|Find the east-west width of the route.|Find the north-south extent.|How often does the next move immediately undo the previous one?"),
"factor":("Positive integers of at least two.",
"Count positive divisors including the number itself.|Sum positive divisors smaller than the input.|How many prime factors are there counting repetitions?|Count distinct prime divisors.|Return the smallest prime factor.|Return the largest prime factor.|Count odd positive divisors.|Count unordered factor pairs including a possible square."),
"spans":("A nonempty list of integer booking intervals with start included and finish excluded. Every booking is nonempty.",
"Count days covered by any booking.|Count all booked days with multiplicity.|Find the longest single booking length.|Find maximum occupancy on any day.|How many days have two or more bookings?|Find the length from first start to last finish, including gaps.|How many days belong to every booking?|How many unordered pairs overlap?"),
"bids":("Nonempty orders of positive (unit price, quantity) pairs, no merging across rows.",
"Find the largest line subtotal.|What is the whole bill?|How many units cost at most three each?|Add unit prices once per line having at least three units.|Count units at the lowest price present.|Find average price per unit rounded down.|Find the savings if each third item per line is free.|Count lines worth at least eight."),
"nested":("Parentheses strings. Each close matches the most recent open still unmatched, if any. Ignore stray closes for nesting.",
"Count opens left over.|How many closes have no partner?|How many pairs are matched?|Find the maximum depth reached.|Count adjacent empty pairs.|How often does a successful match empty the stack?|What is the widest span from a matched open to its close including both ends? Use zero when absent.|Add up interior lengths of every matched pair, counting nested overlap."),
"cards":("Nonempty list of pairs of card values, first and second player respectively.",
"How many rounds did the first player win strictly?|Count ties.|Sum the first player's cards in rounds they won strictly.|Sum the higher card each round, counting one on ties.|Find the absolute difference between the players' overall totals.|Add up the absolute margins of each round.|Find the largest single absolute margin.|Find the larger number of outright wins by either player."),
"set":("Two lists of equal length.","How many distinct values across both?|Count distinct shared values.|Count distinct values only in the first list.|Count distinct values only in the second.|Count distinct values in exactly one list.|Count entries of the first list also present in the second, keeping duplicates.|Count entries of the second found in the first with multiplicity.|Count unique aligned pairs."),
"clean":("Letters and spaces.","Trim spaces on both ends.|Remove only leading spaces.|Remove only trailing spaces.|Make letters lowercase.|Make letters uppercase.|Reverse letter case.|Delete every space.|Normalize whitespace between words and trim ends."),
"line":("Pair of positive integers.","Add the two numbers.|Subtract second from first.|Multiply them.|Round the first divided by second down.|Remainder of first divided by second.|Remainder of second divided by first.|Round first divided by second up.|Round their average down."),
"path":("Slash-separated path with at least two components.","Get final component.|Get first component.|Return everything before the final slash.|Return everything after the first slash.|Delete all slashes.|Return second component.|Return penultimate component.|Middle component, later of two if even."),
"rank":("Lists of five integers.","Smallest value?|Largest value?|Second smallest counting repeats?|Second largest counting repeats?|Return median.|Return floor of mean.|Find the range.|Sum middle three in sorted order."),
"code":("Strings of at least two letters.","Reverse the text.|Keep the even indices starting at zero.|Keep odd indices starting at one.|Rotate left one place.|Rotate right one place.|Take first two letters.|Take last two letters.|Drop both endpoints."),
"scale":("Nonnegative integers.","Convert dollars to cents.|Convert cents to whole dollars dropping change.|Return cents left after extracting whole dollars.|How many whole dollars are needed to cover this price in cents?|Convert minutes to seconds.|Find whole minutes in the given seconds.|Find seconds left over after extracting whole minutes.|How many started minutes for the given seconds?"),
"coords":("Pairs of Cartesian coordinates.","Swap axes.|Rotate by a quarter turn counterclockwise.|Rotate clockwise by a right angle.|Rotate half a turn.|Make both components nonnegative by magnitude.|Reflect across horizontal axis.|Reflect across vertical axis.|Sort coordinates ascending.")}
def reference(k,x):
    if k=="depot":
        stock=0
        vals=[]
        for delta in x:
            before=stock
            stock=sorted([0,stock+delta,5])[1]
            vals.append((stock,stock-before,delta-(stock-before)))
        a,b,c=zip(*vals)
        pos=lambda t:sum(i for i in t if i>0)
        neg=lambda t:-sum(i for i in t if i<0)
        return [a[-1],pos(c),neg(c),a.count(5),a.count(0),neg(b),pos(b),len(c)-c.count(0)]
    if k=="arcs":
        a,b=map(set,zip(*x))
        return [len(a|b),len(a),len(b-a),len(a-b),sum(i==j for i,j in x),len(set(map(frozenset,x))),
                sum(i<j and (j,i) in x for i,j in x),max(Counter(j for i,j in x).values())]
    if k=="stroll":
        path=list(itertools.accumulate((dict(E=1,W=-1,N=1j,S=-1j)[c] for c in x),initial=0j))
        dist=[int(abs(z.real)+abs(z.imag)) for z in path]
        spread=lambda vals:int(max(vals)-min(vals))
        return [dist[-1],int(max(abs(path[-1].real),abs(path[-1].imag))),max(dist),path.count(0)-1,len(set(path)),
                spread([z.real for z in path]),spread([z.imag for z in path]),sum(a==b for a,b in zip(path,path[2:]))]
    if k=="factor":
        d=[i for i in range(1,x+1) if x%i==0]
        primes=[i for i in d[1:] if all(i%j for j in range(2,math.isqrt(i)+1))]
        return [len(d),sum(d)-x,sum(x%(i**e)==0 for i in primes for e in range(1,x.bit_length()+1)),
                len(primes),min(primes),max(primes),sum(i%2 for i in d),(len(d)+1)//2]
    if k=="spans":
        sets=[set(range(a,b)) for a,b in x]
        counts=Counter(itertools.chain(*sets))
        return [len(counts),sum(counts.values()),max(map(len,sets)),max(counts.values()),sum(i>=2 for i in counts.values()),
                max(counts)-min(counts)+1,len(set.intersection(*sets)),sum(bool(a&b) for a,b in itertools.combinations(sets,2))]
    if k=="bids":
        u=[a for a,b in x for _ in range(b)]
        t=[a*b for a,b in x]
        return [max(t),sum(u),sum(i<=3 for i in u),sum(a for a,b in x if b>=3),u.count(min(u)),sum(u)//len(u),
                sum(a*len(range(3,b+1,3)) for a,b in x),sum(i>=8 for i in t)]
    if k=="nested":
        pairs=[]
        for i,t in enumerate(x):
            if t!="(":continue
            bal=1
            for j in range(i+1,len(x)):
                bal+=1 if x[j]=="(" else -1
                if bal==0:
                    pairs.append((i,j))
                    break
        depths=[y.count("(")-y.count(")") for y in [x[:i] for i in range(len(x)+1)]]
        active=[n-min(depths[:i+1]) for i,n in enumerate(depths)]
        return [x.count("(")-len(pairs),x.count(")")-len(pairs),len(pairs),max(active),x.count("()"),
                sum(active[j+1]==0 for i,j in pairs),max((j-i+1 for i,j in pairs),default=0),sum(j-i-1 for i,j in pairs)]
    if k=="cards":
        a,b=zip(*x)
        d=[i-j for i,j in x]
        return [sum(t>0 for t in d),d.count(0),sum(i for i,j in x if i>j),sum(map(max,x)),abs(sum(a)-sum(b)),sum(map(abs,d)),
                max(map(abs,d)),max(sum(t>0 for t in d),sum(t<0 for t in d))]
    if k=="set":
        a,b=map(set,x)
        return [len(a|b),len(a&b),len(a-b),len(b-a),len(a^b),sum(x[0].count(t) for t in b),sum(x[1].count(t) for t in a),
                len(Counter(zip(*x)))]
    if k=="clean":
        return [re.sub("^ +| +$","",x),re.sub("^ +","",x),re.sub(" +$","",x),
                "".join(c.lower() for c in x),"".join(c.upper() for c in x),
                "".join(c.lower() if c.isupper() else c.upper() for c in x),"".join(x.split()),re.sub(" +"," ",x.strip())]
    if k=="line":
        a,b=x
        return [sum(x),a-b,math.prod(x),math.floor(a/b),divmod(a,b)[1],divmod(b,a)[1],math.ceil(a/b),sum(x)//2]
    if k=="path":
        p=x.split("/")
        return [p[-1],p[0],"/".join(p[:-1]),"/".join(p[1:]),"".join(p),p[1],p[-2],p[len(p)//2]]
    if k=="rank":
        a,b,c,d,e=sorted(x)
        return [a,e,b,d,c,math.floor(statistics.mean(x)),e-a,b+c+d]
    if k=="code":
        return ["".join(reversed(x)),"".join(t for i,t in enumerate(x) if i%2==0),"".join(t for i,t in enumerate(x) if i%2),
                x[1:]+x[0],x[-1]+x[:-1],x[0]+x[1],x[-2]+x[-1],x[1:len(x)-1]]
    if k=="scale":
        return [x*100,*divmod(x,100),math.ceil(x/100),x*60,*divmod(x,60),math.ceil(x/60)]
    a,b=x
    return [(b,a),(-b,a),(b,-a),(-a,-b),(abs(a),abs(b)),(a,-b),(-a,b),tuple(sorted(x))]


def sample(k,rng):
    r=rng.randint
    n=r(2,7)
    if k=="depot":return [r(-5,5) for _ in range(n)]
    if k=="arcs":return rng.sample(list(itertools.product(range(4),repeat=2)),n)
    if k in ("stroll","nested","code","clean"):
        return "".join(rng.choices(dict(stroll="NEWS",nested="()",code="abc",clean="aA bB  ")[k],k=n))
    if k=="factor":return r(2,80)
    if k=="spans":return [(t,t+r(1,4)) for t in [r(0,5) for _ in range(n)]]
    if k=="bids":return [(r(1,5),r(1,7)) for _ in range(n)]
    if k=="cards":return [(r(0,4),r(0,4)) for _ in range(n)]
    if k=="set":return [[r(1,4) for _ in range(n)] for _ in range(2)]
    if k=="line":return (r(1,8),r(1,8))
    if k=="path":return "/".join(rng.choices("abc",k=n))
    if k=="rank":return [r(0,5) for _ in range(5)]
    if k=="scale":return r(0,350)
    return (r(-3,3),r(-3,3))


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
        w.check(len(signatures)==8,"incomplete signatures "+k)
        idx=list(range(8))
        rng.shuffle(idx)
        tests=[]
        oracle=[]
        seen=set()
        for i in idx[:(8 if len(modules)<8 else w.WIDTHS[len(modules)])]:
            available=[(x,v) for x,v in cases[:256] if str(x) not in seen and 2<=v.count(v[i])<=4]
            if not available:raise ValueError((k,i,funcs[i]))
            x,v=min(available,key=lambda a:abs(a[1].count(a[1][i])-3))
            seen.add(str(x))
            q=questions.split("|")[order[i]]
            tests.append(f"{q} Observed input {x!r} gives {v[i]!r}.")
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
