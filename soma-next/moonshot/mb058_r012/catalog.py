"""Original read-only SQLite reports, independent Python references, deterministic row draws."""
from collections import defaultdict

CATALOG={}
def add(key,schema,note,queries,tickets):
    sql=queries.strip().splitlines()
    ask=tickets.strip().splitlines()
    assert len(set(sql))==len(set(ask))==8
    CATALOG[key]=(schema,note,sql,ask)

add("cargo",{"Freight":"hub airline crates"},
    "Each shipment has a hub id, airline id and positive crate count.", """
SELECT COUNT(DISTINCT hub) FROM Freight WHERE crates >= 3
SELECT COUNT(DISTINCT airline) FROM Freight WHERE crates >= 3
SELECT COUNT(*) FROM Freight WHERE crates >= 3
SELECT COUNT(*) FROM (SELECT DISTINCT hub,airline FROM Freight WHERE crates >= 3)
SELECT COUNT(*) FROM (SELECT hub FROM Freight GROUP BY hub HAVING SUM(crates) >= 3)
SELECT COUNT(*) FROM (SELECT airline FROM Freight GROUP BY airline HAVING SUM(crates) >= 3)
SELECT COUNT(*) FROM (SELECT hub FROM Freight GROUP BY hub HAVING MIN(crates) >= 3)
SELECT COUNT(*) FROM (SELECT airline FROM Freight GROUP BY airline HAVING MIN(crates) >= 3)
""","""
How many hubs handled a shipment of three or more crates?
How many airlines have ever moved at least three crates on a single shipment?
Number of shipments containing no fewer than three crates, counting every occurrence.
How many different hub and airline combinations handled a shipment of at least three crates?
Count hubs that handled at least three crates in total across their shipments.
Count airlines whose shipments together carried three or more crates.
How many represented hubs never handled a shipment under three crates?
How many represented airlines carried at least three crates on every shipment?
""")
add("library",{"Reader":"card branch","Loan":"card late"},
    "One row per reader card. Each loan belongs to a registered card and late is 0 or 1.", """
SELECT COUNT(*) FROM Reader r WHERE NOT EXISTS (SELECT 1 FROM Loan l WHERE l.card=r.card)
SELECT COUNT(*) FROM Reader r WHERE NOT EXISTS (SELECT 1 FROM Loan l WHERE l.card=r.card AND l.late=1)
SELECT COUNT(*) FROM Reader r WHERE EXISTS (SELECT 1 FROM Loan l WHERE l.card=r.card AND l.late=1)
SELECT COUNT(*) FROM Loan WHERE late=1
SELECT COUNT(DISTINCT branch) FROM Reader r JOIN Loan l ON r.card=l.card WHERE l.late=1
SELECT COUNT(DISTINCT branch) FROM Reader r LEFT JOIN Loan l ON r.card=l.card WHERE l.card IS NULL
SELECT COUNT(*) FROM (SELECT r.card FROM Reader r JOIN Loan l ON r.card=l.card GROUP BY r.card HAVING MIN(l.late)=1)
SELECT COUNT(*) FROM (SELECT r.card FROM Reader r JOIN Loan l ON r.card=l.card GROUP BY r.card HAVING MAX(l.late)=0)
""","""
How many readers have never taken out a loan?
Count cardholders with no overdue loans, including those who never borrowed.
How many readers have been late at least once?
How many individual overdue loans were recorded?
How many branches have at least one reader with a late loan?
Count branches with at least one cardholder who never borrowed anything.
Count readers who borrowed and were late on every loan.
How many active borrowers have always returned their loans on time?
""")
add("publication",{"Revision":"story stamp live"},
    "A stamp is a unique revision time. A live flag of 1 means published and 0 means draft.", """
SELECT COUNT(*) FROM Revision a WHERE live=1 AND stamp=(SELECT MIN(stamp) FROM Revision b WHERE b.story=a.story)
SELECT COUNT(*) FROM Revision a WHERE live=1 AND stamp=(SELECT MAX(stamp) FROM Revision b WHERE b.story=a.story)
SELECT COUNT(DISTINCT story) FROM Revision WHERE live=1
SELECT COUNT(*) FROM Revision WHERE live=1
SELECT COUNT(*) FROM (SELECT story FROM Revision GROUP BY story HAVING MIN(live)=1)
SELECT COUNT(*) FROM (SELECT story FROM Revision GROUP BY story HAVING MAX(live)=0)
SELECT COUNT(DISTINCT a.story) FROM Revision a JOIN Revision b ON b.story=a.story AND b.stamp>a.stamp WHERE a.live=0 AND b.live=1
SELECT COUNT(DISTINCT a.story) FROM Revision a JOIN Revision b ON b.story=a.story AND b.stamp>a.stamp WHERE a.live=1 AND b.live=0
""","""
How many stories first appeared in a published state?
Count stories currently published according to their latest revision.
How many different stories have ever been published?
Count all published revisions, even multiple ones of the same story.
Count stories that have been live on every revision.
How many stories have never progressed beyond draft?
How many stories had a draft followed at some later time by a published version?
How many stories had a published version and a subsequent draft?
""")
add("campus",{"Visit":"student room"},
    "Every row logs one visit by a student to a room. Repeated visits count separately.", """
SELECT COUNT(*) FROM (SELECT student FROM Visit GROUP BY student HAVING COUNT(*) >= 2)
SELECT COUNT(*) FROM (SELECT student FROM Visit GROUP BY student HAVING COUNT(DISTINCT room) >= 2)
SELECT COUNT(*) FROM (SELECT room FROM Visit GROUP BY room HAVING COUNT(*) >= 2)
SELECT COUNT(*) FROM (SELECT room FROM Visit GROUP BY room HAVING COUNT(DISTINCT student) >= 2)
SELECT COUNT(*) FROM (SELECT student FROM Visit GROUP BY student HAVING COUNT(*) = 2)
SELECT COUNT(*) FROM (SELECT room FROM Visit GROUP BY room HAVING COUNT(*) = 2)
SELECT COUNT(*) FROM (SELECT student,room FROM Visit GROUP BY student,room HAVING COUNT(*) >= 2)
SELECT COUNT(*) FROM (SELECT student,room FROM Visit GROUP BY student,room HAVING COUNT(*) = 2)
""","""
How many students logged at least two visits across campus?
How many students visited more than one room?
How many rooms were visited on two or more occasions?
Count rooms used by at least two different students.
Count students who made exactly two visits in all.
How many rooms received exactly two visits in total?
Count student and room pairs with repeat visits to that room by that student.
Count student and room pairs appearing exactly twice.
""")
add("stock",{"Bin":"planned actual"},
    "Each bin has a planned and an actual quantity. NULL indicates an unknown number. Zero is a known quantity.", """
SELECT COUNT(*) FROM Bin WHERE planned IS NULL AND actual IS NOT NULL
SELECT COUNT(*) FROM Bin WHERE actual IS NULL AND planned IS NOT NULL
SELECT COUNT(*) FROM Bin WHERE planned IS NULL OR actual IS NULL
SELECT COUNT(*) FROM Bin WHERE actual IS NULL AND planned IS NULL
SELECT COUNT(*) FROM Bin WHERE actual < planned
SELECT COUNT(*) FROM Bin WHERE COALESCE(actual,0) < COALESCE(planned,0)
SELECT COUNT(*) FROM Bin WHERE actual = planned
SELECT COUNT(*) FROM Bin WHERE COALESCE(actual,0) = COALESCE(planned,0)
""","""
How many bins were counted but had no plan recorded?
How many bins with a plan still await a count?
How many bins are missing at least one of the two figures?
How many bins lack both the planned quantity and the physical count?
Count confirmed shortages where both quantities are known.
Count shortages assuming each absent quantity stands for zero.
Count exact matches where the plan and count were both recorded.
How often do the tallies agree when blanks default to zero on either side?
""")
add("lab",{"Assay":"site value"},
    "Each row is a lab measurement. Average means arithmetic mean without rounding.", """
SELECT COUNT(*) FROM Assay WHERE value > (SELECT AVG(value) FROM Assay)
SELECT COUNT(*) FROM Assay a WHERE value > (SELECT AVG(value) FROM Assay b WHERE b.site=a.site)
SELECT COUNT(*) FROM Assay WHERE value < (SELECT AVG(value) FROM Assay)
SELECT COUNT(*) FROM Assay a WHERE value < (SELECT AVG(value) FROM Assay b WHERE b.site=a.site)
SELECT COUNT(DISTINCT site) FROM Assay WHERE value > (SELECT AVG(value) FROM Assay)
SELECT COUNT(DISTINCT site) FROM Assay WHERE value < (SELECT AVG(value) FROM Assay)
SELECT COUNT(*) FROM (SELECT site FROM Assay GROUP BY site HAVING AVG(value) > (SELECT AVG(value) FROM Assay))
SELECT COUNT(*) FROM (SELECT site FROM Assay GROUP BY site HAVING AVG(value) < (SELECT AVG(value) FROM Assay))
""","""
How many readings exceed the overall average?
How many readings exceed the average for their own site?
How many readings fall below the overall average?
How many readings fall below their respective site averages?
Count distinct sites reporting any value above the pooled average.
Count distinct sites reporting any value below the pooled average.
How many sites have a site mean above the mean of all measurements pooled together?
How many sites have a site mean below the mean of all measurements pooled together?
""")
add("rail",{"Leg":"origin destination"},
    "Legs are unique directed rail services between distinct stations. A two-leg trip can return to its start.", """
SELECT COUNT(*) FROM Leg a JOIN Leg b ON a.destination=b.origin
SELECT COUNT(*) FROM Leg a JOIN Leg b ON a.destination=b.origin WHERE a.origin<>b.destination
SELECT COUNT(*) FROM Leg a JOIN Leg b ON a.destination=b.origin WHERE a.origin=b.destination
SELECT COUNT(DISTINCT a.destination) FROM Leg a JOIN Leg b ON a.destination=b.origin
SELECT COUNT(DISTINCT a.origin) FROM Leg a JOIN Leg b ON a.destination=b.origin WHERE a.origin<>b.destination
SELECT COUNT(DISTINCT b.destination) FROM Leg a JOIN Leg b ON a.destination=b.origin WHERE a.origin<>b.destination
SELECT COUNT(*) FROM (SELECT DISTINCT a.origin,b.destination FROM Leg a JOIN Leg b ON a.destination=b.origin WHERE a.origin<>b.destination)
SELECT COUNT(*) FROM Leg a JOIN Leg b ON a.destination=b.origin JOIN Leg c ON c.origin=a.origin AND c.destination=b.destination
""","""
How many two-leg trips are available, counting every connection?
How many two-leg itineraries finish somewhere other than their starting station?
How many two-leg out-and-back trips are possible, distinguishing where they start?
How many different stations could serve as the connection point on any two-leg trip?
How many starting stations allow a two-leg trip to a different destination?
How many final stations can be reached by two legs from a different starting station?
Count distinct ordered endpoint pairs of different stations connected by a two-leg trip.
How many two-leg trips have an alternative direct leg between the same endpoints in the same direction?
""")
add("greenhouse",{"Reading":"house stamp temp"},
    "Each row is a temperature at a unique time. A change compares consecutive readings in time order within one house.", """
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE jump>0
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE jump<0
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE jump=0
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE ABS(jump)>=2
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(DISTINCT house) FROM d WHERE jump>0
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(DISTINCT house) FROM d WHERE jump<0
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE jump>=2
WITH d AS (SELECT house,temp-LAG(temp) OVER(PARTITION BY house ORDER BY stamp) AS jump FROM Reading) SELECT COUNT(*) FROM d WHERE jump<=-2
""","""
How many times did a house warm up?
How many times did a house cool down?
How many successive measurements within a house stayed the same?
How many changes were at least two degrees in either direction?
How many houses showed an increase at least once?
How many houses showed a decrease at least once?
How often did the temperature rise at least two degrees in one step?
How often did the temperature fall at least two degrees in one step?
""")

def draw(k,rng):
    n=rng.randint(4,9)
    rnd=rng.randrange
    if k=="cargo":return [[(rnd(4),rnd(4),rnd(1,6)) for _ in range(n)]]
    if k=="library":
        a=rnd(3,6)
        return [[(i,rnd(3)) for i in range(a)],[(rnd(a),rnd(2)) for _ in range(rnd(2,7))]]
    if k in ("publication","greenhouse"):
        data=[(rnd(3),i,rnd(2 if k=="publication" else 6)) for i in range(n)]
        rng.shuffle(data)
        return [data]
    if k=="campus":return [[(rnd(4),rnd(4)) for _ in range(n)]]
    if k=="stock":return [[tuple(rng.choices([None,None,0,1,2,3],k=2)) for _ in range(n)]]
    if k=="lab":return [[(rnd(3),rnd(6)) for _ in range(n)]]
    if k=="rail":return [rng.sample([(i,j) for i in range(5) for j in range(5) if i!=j],rnd(3,7))]
    raise ValueError(k)

def reference(k,data):
    a=data[0]
    if k=="cargo":
        large=[(h,c) for h,c,q in a if q>=3]
        def group(i,fold):
            return sum(fold(t[2] for t in a if t[i]==x)>=3 for x in {r[i] for r in a})
        return [len({r[0] for r in large}),len({r[1] for r in large}),len(large),len(set(large)),
                group(0,sum),group(1,sum),group(0,min),group(1,min)]
    if k=="library":
        late=[r for r,x in data[1] if x]
        clean={r for r,x in data[1] if not x}
        unpaid=set(late)
        active=clean|unpaid
        branch=dict(a)
        absent=set(branch)-active
        return [len(absent),len(a)-len(unpaid),len(unpaid),len(late),len({branch[x] for x in unpaid}),
                len({branch[x] for x in absent}),len(unpaid-clean),len(clean-unpaid)]
    if k in ("publication","greenhouse"):
        records=defaultdict(list)
        for who,t,value in sorted(a):records[who].append(value)
        if k=="publication":
            rows=list(records.values())
            return [sum(t[0] for t in rows),sum(t[-1] for t in rows),sum(map(any,rows)),sum(map(sum,rows)),
                sum(map(all,rows)),sum(not any(t) for t in rows),
                sum(any(b>c for c,b in zip(t,t[1:])) for t in rows),
                sum(any(b<c for c,b in zip(t,t[1:])) for t in rows)]
        changes={i:[b-c for c,b in zip(t,t[1:])] for i,t in records.items()}
        dif=[v for t in changes.values() for v in t]
        return [sum(d>0 for d in dif),sum(d<0 for d in dif),dif.count(0),sum(abs(d)>=2 for d in dif),
                sum(any(d>0 for d in t) for t in changes.values()),sum(any(d<0 for d in t) for t in changes.values()),
                sum(d>=2 for d in dif),sum(d<=-2 for d in dif)]
    if k=="campus":
        def cnt(v,exact=False):
            return sum(v.count(x)==2 if exact else v.count(x)>1 for x in set(v))
        s,r=map(list,zip(*a))
        return [cnt(s),cnt([x for x,_ in set(a)]),cnt(r),cnt([x for _,x in set(a)]),cnt(s,True),cnt(r,True),cnt(a),cnt(a,True)]
    if k=="stock":
        known=[(x,y) for x,y in a if x is not None and y is not None]
        return [sum(x is None and y is not None for x,y in a),sum(x is not None and y is None for x,y in a),
                len(a)-len(known),a.count((None,None)),sum(x>y for x,y in known),sum((x or 0)>(y or 0) for x,y in a),
                sum(x==y for x,y in known),sum((x or 0)==(y or 0) for x,y in a)]
    if k=="lab":
        sites={s:[v for j,v in a if j==s] for s,_ in a}
        from fractions import Fraction
        avg=lambda t:Fraction(sum(t),len(t))
        m=avg([v for _,v in a])
        return [sum(v>m for _,v in a),sum(v>avg(sites[s]) for s,v in a),
                sum(v<m for _,v in a),sum(v<avg(sites[s]) for s,v in a),
                sum(max(t)>m for t in sites.values()),sum(min(t)<m for t in sites.values()),
                sum(avg(t)>m for t in sites.values()),sum(avg(t)<m for t in sites.values())]
    if k=="rail":
        adj={x:[y for i,y in a if i==x] for x in range(5)}
        trips=[(x,y,z) for x in adj for y in adj[x] for z in adj[y]]
        diff=[(x,z) for x,y,z in trips if x!=z]
        return [len(trips),len(diff),len(trips)-len(diff),len({y for _,y,_ in trips}),len({x for x,_ in diff}),
                len({z for _,z in diff}),len(set(diff)),sum(pair in a for pair in diff)]
    raise ValueError(k)
