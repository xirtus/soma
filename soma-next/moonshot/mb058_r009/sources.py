"""New code routing fixtures. These local trusted routines are the only code under test."""
def depot_a(log):
    stock = 0
    for order in log:
        stock = min(5, max(0, stock + order))
    return stock

def depot_b(log):
    stock = 0
    lost = 0
    for order in log:
        lost += max(0, stock + order - 5)
        stock = min(5, max(0, stock + order))
    return lost

def depot_c(log):
    stock = 0
    lost = 0
    for order in log:
        lost += max(0, -stock - order)
        stock = min(5, max(0, stock + order))
    return lost

def depot_d(log):
    stock = 0
    count = 0
    for order in log:
        stock = min(5, max(0, stock + order))
        count += stock == 5
    return count

def depot_e(log):
    stock = 0
    count = 0
    for order in log:
        stock = min(5, max(0, stock + order))
        count += stock == 0
    return count

def depot_f(log):
    stock = 0
    total = 0
    for order in log:
        if order < 0:
            total += min(stock, -order)
        stock = min(5, max(0, stock + order))
    return total

def depot_g(log):
    stock = 0
    total = 0
    for order in log:
        if order > 0:
            total += min(5-stock, order)
        stock = min(5, max(0, stock + order))
    return total

def depot_h(log):
    stock = 0
    count = 0
    for order in log:
        count += not 0 <= stock + order <= 5
        stock = min(5, max(0, stock + order))
    return count

def arcs_a(edges):
    values = set()
    for a,b in edges:
        values.add(a)
        values.add(b)
    return len(values)

def arcs_b(edges):
    starts = set()
    for a,b in edges:
        starts.add(a)
    return len(starts)

def arcs_c(edges):
    sources, dest = set(), set()
    for a,b in edges:
        sources.add(a)
        dest.add(b)
    return len(dest - sources)

def arcs_d(edges):
    sources, dest = set(), set()
    for a,b in edges:
        sources.add(a)
        dest.add(b)
    return len(sources - dest)

def arcs_e(edges):
    seen = set()
    result = 0
    for a,b in edges:
        if a == b:
            result += 1
    return result

def arcs_f(edges):
    seen = set()
    for a,b in edges:
        seen.add((min(a,b),max(a,b)))
    return len(seen)

def arcs_g(edges):
    result = 0
    for a,b in edges:
        if a != b and (b,a) in edges:
            result += 1
    return result // 2

def arcs_h(edges):
    result = {}
    for a,b in edges:
        result[b] = result.get(b,0) + 1
    return max(result.values())

def stroll_a(s):
    x = y = 0
    for c in s:
        x += (c=="E") - (c=="W")
        y += (c=="N") - (c=="S")
    return abs(x)+abs(y)

def stroll_b(s):
    x = y = 0
    for c in s:
        x += (c=="E") - (c=="W")
        y += (c=="N") - (c=="S")
    return max(abs(x),abs(y))

def stroll_c(s):
    x = y = 0
    result = 0
    for c in s:
        x += (c=="E") - (c=="W")
        y += (c=="N") - (c=="S")
        result = max(result, abs(x)+abs(y))
    return result

def stroll_d(s):
    x = y = 0
    result = 0
    for c in s:
        x += (c=="E") - (c=="W")
        y += (c=="N") - (c=="S")
        result += not (x or y)
    return result

def stroll_e(s):
    x = y = 0
    seen = {(0,0)}
    for c in s:
        x += (c=="E") - (c=="W")
        y += (c=="N") - (c=="S")
        seen.add((x,y))
    return len(seen)

def stroll_f(s):
    x = 0
    lo = hi = 0
    for c in s:
        x += (c=="E") - (c=="W")
        lo,hi = min(lo,x),max(hi,x)
    return hi-lo

def stroll_g(s):
    y = 0
    lo = hi = 0
    for c in s:
        y += (c=="N") - (c=="S")
        lo,hi = min(lo,y),max(hi,y)
    return hi-lo

def stroll_h(s):
    total = 0
    back = {"E":"W", "N":"S", "W":"E", "S":"N"}
    for a,b in zip(s,s[1:]):
        if a == back[b]:
            total += 1
    return total

def factor_a(n):
    result = 0
    for x in range(1,n+1):
        if n%x == 0:
            result += 1
    return result

def factor_b(n):
    result = 0
    for x in range(1,n):
        if n%x == 0:
            result += x
    return result

def factor_c(n):
    result = 0
    x = 2
    while n > 1:
        while n%x == 0:
            result += 1
            n //= x
        x += 1
    return result

def factor_d(n):
    result = 0
    x = 2
    while n > 1:
        if n%x == 0:
            result += 1
        while n%x == 0:
            n //= x
        x += 1
    return result

def factor_e(n):
    for x in range(2,n+1):
        if n%x == 0:
            return x

def factor_f(n):
    result = 0
    for x in range(2,n+1):
        while n%x == 0:
            result = x
            n //= x
    return result

def factor_g(n):
    result = 0
    for x in range(1,n+1,2):
        result += n%x == 0
    return result

def factor_h(n):
    value = 0
    for x in range(1,n+1):
        if x*x > n:
            break
        value += n%x == 0
    return value

def spans_a(pairs):
    days = set()
    for a,b in pairs:
        days.update(range(a,b))
    return len(days)

def spans_b(pairs):
    total = 0
    for a,b in pairs:
        total += b-a
    return total

def spans_c(pairs):
    longest = 0
    for a,b in pairs:
        longest = max(longest,b-a)
    return longest

def spans_d(pairs):
    active = {}
    for a,b in pairs:
        for i in range(a,b):
            active[i] = active.get(i,0)+1
    return max(active.values())

def spans_e(pairs):
    active = {}
    for a,b in pairs:
        for i in range(a,b):
            active[i] = active.get(i,0)+1
    return sum(v>1 for v in active.values())

def spans_f(pairs):
    first,last = pairs[0]
    for a,b in pairs[1:]:
        first = min(first,a)
        last = max(last,b)
    return last-first

def spans_g(pairs):
    first,last = pairs[0]
    for a,b in pairs[1:]:
        first = max(first,a)
        last = min(last,b)
    return max(0,last-first)

def spans_h(pairs):
    hits = 0
    for i,(a,b) in enumerate(pairs):
        for c,d in pairs[i+1:]:
            hits += a < d and c < b
    return hits

def bids_a(xs):
    best = 0
    for price,count in xs:
        best = max(best, price * count)
    return best

def bids_b(xs):
    cost = 0
    for price,count in xs:
        cost += price * count
    return cost

def bids_c(xs):
    total = 0
    for price,count in xs:
        if price <= 3:
            total += count
    return total

def bids_d(xs):
    total = 0
    for price,count in xs:
        if count >= 3:
            total += price
    return total

def bids_e(xs):
    best = min(price for price,count in xs)
    total = 0
    for price,count in xs:
        if price == best:
            total += count
    return total

def bids_f(xs):
    total = units = 0
    for price,count in xs:
        total += price * count
        units += count
    return total // units

def bids_g(xs):
    total = 0
    for price,count in xs:
        total += price * (count // 3)
    return total

def bids_h(xs):
    total = 0
    for price,count in xs:
        if price * count >= 8:
            total += 1
    return total

def nested_a(s):
    stack = []
    for c in s:
        if c == '(':
            stack.append(c)
        elif stack:
            stack.pop()
    return len(stack)

def nested_b(s):
    depth = total = 0
    for c in s:
        if c == '(':
            depth += 1
        elif depth:
            depth -= 1
        else:
            total += 1
    return total

def nested_c(s):
    depth = total = 0
    for c in s:
        if c == '(':
            depth += 1
        elif depth:
            depth -= 1
            total += 1
    return total

def nested_d(s):
    peak = depth = 0
    for c in s:
        depth = depth+1 if c == '(' else max(0,depth-1)
        peak = max(peak,depth)
    return peak

def nested_e(s):
    value = 0
    for i,c in enumerate(s[:-1]):
        value += c == '(' and s[i+1] == ')'
    return value

def nested_f(s):
    depth = hits = 0
    for c in s:
        if c == '(':
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                hits += 1
    return hits

def nested_g(s):
    stack = []
    total = 0
    for i,c in enumerate(s):
        if c == '(':
            stack.append(i)
        elif stack:
            total = max(total, i-stack.pop()+1)
    return total

def nested_h(s):
    stack = []
    total = 0
    for i,c in enumerate(s):
        if c == '(':
            stack.append(i)
        elif stack:
            total += i-stack.pop()-1
    return total

def cards_a(xs):
    total = 0
    for a,b in xs:
        total += a>b
    return total

def cards_b(xs):
    total = 0
    for a,b in xs:
        if a==b:
            total += 1
    return total

def cards_c(xs):
    total = 0
    for a,b in xs:
        if a>b:
            total += a
    return total

def cards_d(xs):
    total = 0
    for a,b in xs:
        total += max(a,b)
    return total

def cards_e(xs):
    total = 0
    for a,b in xs:
        total += a-b
    return abs(total)

def cards_f(xs):
    total = 0
    for a,b in xs:
        total += abs(a-b)
    return total

def cards_g(xs):
    result = 0
    for a,b in xs:
        result = max(result,abs(a-b))
    return result

def cards_h(xs):
    first = second = 0
    for a,b in xs:
        if a>b:
            first += 1
        if b>a:
            second += 1
    return max(first,second)

def set_a(x):return len(set(x[0])|set(x[1]))
def set_b(x):return len(set(x[0])&set(x[1]))
def set_c(x):return len(set(x[0])-set(x[1]))
def set_d(x):return len(set(x[1])-set(x[0]))
def set_e(x):return len(set(x[0])^set(x[1]))
def set_f(x):return sum(i in x[1] for i in x[0])
def set_g(x):return sum(i in x[0] for i in x[1])
def set_h(x):return len(set(zip(*x)))

def clean_a(s):return s.strip()
def clean_b(s):return s.lstrip()
def clean_c(s):return s.rstrip()
def clean_d(s):return s.lower()
def clean_e(s):return s.upper()
def clean_f(s):return s.swapcase()
def clean_g(s):return s.replace(" ","")
def clean_h(s):return " ".join(s.split())

def line_a(x):return x[0]+x[1]
def line_b(x):return x[0]-x[1]
def line_c(x):return x[0]*x[1]
def line_d(x):return x[0]//x[1]
def line_e(x):return x[0]%x[1]
def line_f(x):return x[1]%x[0]
def line_g(x):return (x[0]+x[1]-1)//x[1]
def line_h(x):return (x[0]+x[1])//2

def path_a(s):return s.split("/")[-1]
def path_b(s):return s.split("/")[0]
def path_c(s):return s.rsplit("/",1)[0]
def path_d(s):return s.split("/",1)[1]
def path_e(s):return s.replace("/","")
def path_f(s):return s.split("/")[1]
def path_g(s):return s.split("/")[-2]
def path_h(s):return s.split("/")[len(s.split("/"))//2]

def rank_a(x):return min(x)
def rank_b(x):return max(x)
def rank_c(x):return sorted(x)[1]
def rank_d(x):return sorted(x)[-2]
def rank_e(x):return sorted(x)[2]
def rank_f(x):return sum(x)//5
def rank_g(x):return max(x)-min(x)
def rank_h(x):return sum(sorted(x)[1:-1])

def code_a(s):return s[::-1]
def code_b(s):return s[::2]
def code_c(s):return s[1::2]
def code_d(s):return s[1:]+s[:1]
def code_e(s):return s[-1:]+s[:-1]
def code_f(s):return s[:2]
def code_g(s):return s[-2:]
def code_h(s):return s[1:-1]

def scale_a(x):return x*100
def scale_b(x):return x//100
def scale_c(x):return x%100
def scale_d(x):return (x+99)//100
def scale_e(x):return x*60
def scale_f(x):return x//60
def scale_g(x):return x%60
def scale_h(x):return (x+59)//60

def coords_a(t):return (t[1],t[0])
def coords_b(t):return (-t[1],t[0])
def coords_c(t):return (t[1],-t[0])
def coords_d(t):return (-t[0],-t[1])
def coords_e(t):return (abs(t[0]),abs(t[1]))
def coords_f(t):return (t[0],-t[1])
def coords_g(t):return (-t[0],t[1])
def coords_h(t):return (min(t),max(t))
