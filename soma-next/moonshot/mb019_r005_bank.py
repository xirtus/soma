"""Fresh matched calculator bank. Only question text is rendered to the model."""
from functools import lru_cache
import itertools
import math
import random
import statistics

SEED=19005
FORMS=("plain","scenario")
FAMILIES=("annulus","derangements","calendar","rounding","euclid","zeros","prime_factors","cube_root",
          "intersection","tiered","ternary","josephus","cutting","dice","balanced","interest",
          "triangle","run","duty","binary_search","tree","tournament","inversions","hamming")
DIAGNOSTIC="squares_control"


@lru_cache(maxsize=1)
def fixture():
    rng=random.Random(SEED)
    draw=rng.randint
    rows=[]
    for j in range(12):
        def add(name,answer,check,plain,scenario):
            if type(answer)!=int or type(check)!=int or answer!=check:
                raise ValueError((name,j,answer,check))
            for form,text in zip(FORMS,(plain,scenario)):
                rows.append(dict(id=f"{name}-{j}-{form}",family=name,instance=j,form=form,
                                question=text,expected=answer,check=check))
        if j<6:
            a,b=draw(2,6),10+2*j
            disk=lambda n:sum(2*math.isqrt(n*n-x*x)+1 for x in range(-n,n+1))
            add("annulus",disk(b)-disk(a),sum(a*a<x*x+y*y<=b*b for x in range(-b,b+1) for y in range(-b,b+1)),
                f"Count integer pairs (x,y) with {a}**2 < x*x+y*y <= {b}**2.",
                f"A circular target centered at the origin includes grid points farther than radius {a} and no farther than radius {b}. How many points with integer coordinates score?")
            n=4+j
            u,v=1,0
            for k in range(2,n+1):u,v=v,(k-1)*(u+v)
            add("derangements",v,sum((-1)**k*(math.factorial(n)//math.factorial(k)) for k in range(n+1)),
                f"How many permutations of 1 through {n} have no fixed point?",
                f"There are {n} people with one distinct hat each. Redistribute all hats, one per person. How many assignments give nobody their own hat?")
            n,a=52+17*j,draw(0,6)
            add("calendar",sum((a+i)%7<5 for i in range(n)),n//7*5+sum(1 for i in range(n%7) if (a+i)%7<=4),
                f"Count weekdays in {n} consecutive days starting on day {a}, where Monday=0 and Sunday=6. Include the first day.",
                f"A shop opens Monday to Friday. Beginning on {('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday')[a]}, how many days is it open in the next {n} days counting today?")
            a,b=201+173*j,draw(8,37)
            add("rounding",(a*b+50)//100,min(range(a+1),key=lambda t:(abs(100*t-a*b),-t)),
                f"Round {b} percent of {a} to the nearest integer, with halves rounded upward.",
                f"A price of {a} cents incurs a {b} percent fee. Calculate the fee alone in cents, nearest cent with ties up.")
            a,b=761+j*109,draw(127,452)
            def euclid(u,v):
                return 0 if v==0 else 1+euclid(v,u%v)
            u,v,count=a,b,0
            while v:
                u,v=v,u-u//v*v
                count+=1
            add("euclid",count,euclid(a,b),
                f"Starting with a={a}, b={b}, count the Euclidean algorithm remainder steps until b=0, including the last remainder.",
                f"A machine holds the pair ({a},{b}). Each tick replaces (a,b) by (b,a mod b). How many ticks until the second number first vanishes?")
            n=68+24*j
            add("zeros",sum(n//5**k for k in range(1,5)),len(str(math.factorial(n)))-len(str(math.factorial(n)).rstrip('0')),
                f"Count the trailing decimal zeros of {n} factorial.",
                f"Multiply the integers 1 through {n}. How many consecutive zeros end the resulting decimal numeral?")
            n=2**draw(1,3)*3*([5,7,11,13,17,19][j])
            prime=lambda d:all(d%k for k in range(2,math.isqrt(d)+1))
            add("prime_factors",5+[5,7,11,13,17,19][j],sum(x for x in range(2,n+1) if n%x==0 and prime(x)),
                f"Sum the distinct prime divisors of {n}.",
                f"Factor {n}. Each different prime factor contributes its value once regardless of exponent. What is the total?")
            n=12000+3412*j+draw(11,314)
            add("cube_root",max(t for t in range(50) if t**3<=n),next(t for t in range(1,51) if t*t*t>n)-1,
                f"Find the largest integer k with k cubed at most {n}.",
                f"A cube is built of identical unit blocks. Given {n} blocks, what is the longest possible whole-number edge of a solid cube?")
            a,b,c,d=draw(-15,0),10+j,2,draw(17,39)
            add("intersection",max(0,min(b,d)-max(a,c)+1),len(set(range(a,b+1))&set(range(c,d+1))),
                f"How many integers occur in both closed intervals [{a},{b}] and [{c},{d}]?",
                f"Two logs cover consecutive dates numbered {c} through {d} and {a} through {b}, all endpoints included. Count shared dates.")
            n,m,p,q=122+17*j,draw(20,70),draw(5,9),draw(2,4)
            add("tiered",m*p+(n-m)*q,sum(p if t<=m else q for t in range(1,n+1)),
                f"For {n} units charge {p} each for the first {m} and {q} each thereafter. Compute the total.",
                f"A print run has {n} copies. Each copy beyond number {m} costs {q} cents; earlier copies including number {m} cost {p} cents apiece. Give the bill in cents.")
            n=311+137*j
            def tern(t):return 0 if t==0 else int(t%3!=0)+tern(t//3)
            add("ternary",tern(n),sum((n//(3**t))%3!=0 for t in range(9)),
                f"How many nonzero digits occur in the base-three representation of {n}?",
                f"Encode {n} using ternary place values. Count the positions that contain either 1 or 2.")
            n,k=12+7*j,draw(3,8)
            people=list(range(n))
            pos=last=0
            while len(people)>1:
                pos=(pos+k-1)%len(people)
                people.pop(pos)
            for m in range(2,n+1):last=(last+k)%m
            add("josephus",last,people[0],
                f"Josephus problem with {n} players labeled 0 through {n-1}. Start counting player 0 as 1, eliminate every {k}th, resume at the next survivor. Return the final label.",
                f"Seats numbered 0 to {n-1} form a circle. Start on zero, advance {k-1} surviving seats and remove that seat. Repeat from its successor until one remains. What is its number?")
            n,a,b,p,q=91+j*11,draw(4,7),draw(8,11),draw(4,9),draw(9,15)
            dp=[0]
            for t in range(1,n+1):dp.append(max(dp[-1],dp[t-a]+p if t>=a else 0,dp[t-b]+q if t>=b else 0))
            add("cutting",dp[n],max(i*p+((n-i*a)//b)*q for i in range(n//a+1)),
                f"Cut a rod of length {n} into any number of lengths {a} and {b} worth {p} and {q} respectively. Scrap is allowed. Maximize total value.",
                f"A factory has {n} units of material. A small part earns {p} for {a} units; a large part earns {q} for {b} units. With whole parts only and no other costs, find maximum earnings.")
            s,t=6+j,8+2*j
            add("dice",sum(a+b+c==t for a,b,c in itertools.product(range(1,s+1),repeat=3)),
                sum((-1)**i*math.comb(3,i)*math.comb(t-i*s-1,2) for i in range(4) if t-i*s>=3),
                f"How many ordered triples of integers in [1,{s}] sum to {t}?",
                f"Three differently colored dice have faces 1 through {s}. How many outcomes give total {t}?")
            n=4+j
            ways=[1]
            for k in range(1,n+1):ways.append(sum(ways[t]*ways[k-1-t] for t in range(k)))
            add("balanced",ways[n],math.comb(2*n,n)//(n+1),
                f"Count well-formed strings consisting of {n} pairs of parentheses.",
                f"A log has {n} starts and {n} stops. In every prefix, starts must be at least as frequent as stops. How many different start/stop strings are possible?")
            n,a,p=6+j,draw(1000,3000),draw(3,8)
            x=a
            for _ in range(n):x+=x*p//100
            def interest(v,t):return v if t==0 else interest(v*(100+p)//100,t-1)
            add("interest",x,interest(a,n),
                f"Start at {a}. Increase the value by {p} percent and round down to an integer each time. Return the final value after {n} increases.",
                f"An account starts with {a} cents. Each year add {p} percent of the current balance, dropping fractional cents. What balance in cents follows {n} years?")
            a,b,c,d=11+j,draw(1,6),draw(-9,-2),draw(9,21)
            add("triangle",abs(a*d-b*c),abs(a*(d-0)+c*(0-b)),
                f"Return twice the area of the triangle with vertices (0,0), ({a},{b}), ({c},{d}).",
                f"A sail spans the origin and points ({c},{d}) and ({a},{b}) on a coordinate grid. What is its triangular area multiplied by two?")
            n=35643+711*j
            x,count=n,0
            while x:x&=x<<1;count+=1
            add("run",count,max(map(len,bin(n)[2:].split('0'))),
                f"Find the longest run of consecutive ones in the binary digits of {n}. Return its length.",
                f"Read {n} in base two. What is the largest number of adjacent bits all equal to one?")
            n,a,b=70+j*11,draw(3,8),draw(3,9)
            add("duty",n//(a+b)*a+min(a,n%(a+b)),sum(t%(a+b)<a for t in range(n)),
                f"A signal repeats {a} on ticks then {b} off ticks starting on. Count on ticks among the first {n}.",
                f"A pump runs for {a} minutes then rests for {b}, cycling continuously. It starts running now. During {n} minutes how many minutes will it run?")
            n,a=300+21*j,draw(2,297)
            def probes(l,h):
                m=(l+h)//2
                return 1 if m==a else 1+(probes(l,m-1) if a<m else probes(m+1,h))
            l,h,count=1,n,0
            while l<=h:
                m=(l+h)//2;count+=1
                if a==m:break
                if a<m:h=m-1
                else:l=m+1
            add("binary_search",count,probes(1,n),
                f"Binary search integers 1 through {n} inclusive for {a}. Probe floor((low+high)/2), discard the probe when narrowing. How many probes including the hit?",
                f"In a guessing game the secret is {a} from 1 to {n}. Each guess is the lower middle of the remaining possible integers. Remove all inconsistent answers. Count guesses through success.")
            a,n=draw(2,5),4+j
            add("tree",(a**(n+1)-1)//(a-1),sum(a**i for i in range(n+1)),
                f"Count all nodes in a perfect {a}-ary tree of height {n}, root at depth zero.",
                f"A directory contains {a} folders, each branching into {a} more until depth {n}. Including the starting directory at level zero, how many directories exist?")
            n,a=15+3*j,draw(3,5)
            add("tournament",sum(n-i-1 for i in range(n))*a,math.comb(n,2)*a,
                f"In a league of {n} teams each pair plays exactly {a} games. How many games are played?",
                f"Each of {n} players meets every other player {a} times. Count distinct two-player matches.")
            n,a,b=9+j,draw(3,13),draw(14,26)
            seq=[a*i%b for i in range(n)]
            q=seq[:];moves=0
            for i in range(n):
                for k in range(1,n-i):
                    if q[k-1]>q[k]:q[k-1],q[k]=q[k],q[k-1];moves+=1
            add("inversions",moves,sum(x>y for x,y in itertools.combinations(seq,2)),
                f"Count strict inversions in the sequence ({a}*i) mod {b}, for i=0 through {n-1} in order.",
                f"At positions 0 through {n-1}, place the remainder of {a} times the position divided by {b}. Count pairs where the earlier value is larger.")
            a,b=10099+j*613,draw(25000,57100)
            add("hamming",bin(a^b).count('1'),sum(x!=y for x,y in zip(f"{a:016b}",f"{b:016b}")),
                f"Find the Hamming distance between the 16-bit binary encodings of {a} and {b}.",
                f"Two unsigned 16-bit registers store {b} and {a}. How many bit positions must flip to change one into the other?")
        a,d,n=draw(3,19),draw(2,7),83+j
        add(DIAGNOSTIC,n*a*a+a*d*n*(n-1)+d*d*n*(n-1)*(2*n-1)//6,
            sum((a+i*d)**2 for i in range(n)),
            f"Sum the squares of the first {n} terms of the arithmetic progression starting at {a} with common difference {d}.",
            f"A sequence starts with {a}. Add {d} at each step. Square each of its first {n} values and add those squares. What total do you get?")
    if len(rows)!=312 or len({r["question"] for r in rows})!=312:
        raise ValueError("bank coverage")
    return tuple(rows)
