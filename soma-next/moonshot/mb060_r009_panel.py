"""Independent synthetic E panel. Documents are unexecuted language samples."""
PROSE = """
Before the first ferry of the season could carry passengers, the harbor master asked us to mark the channel again. Ice had dragged one buoy a surprising distance and left a second one perched on the mud. At low tide the remains of a wooden pier were visible beyond the turn. We waited for water deep enough to bring the launch alongside and measured the gap twice. The chart at the ticket office still showed a straight approach, so I took it down and drew in the bend.

The town library lends cake pans in an assortment of shapes. A borrower can take one home for a week with a regular library card. Each pan comes with a photograph of the finished cake and a slip of paper showing how much batter to prepare. Staff wash the pans on return and inspect the corners where icing tends to collect. The train and the castle are popular in spring. In October there is usually a waiting list for the smaller of the two pumpkins.

A dry stone wall can survive considerable movement in the ground below it. Its two outer faces lean slightly inward and large stones span the width at intervals. Between the faces, smaller fragments are packed by hand to keep the larger blocks from rocking. Water drains freely through the gaps. When a sheep pushes a loose stone off the top, a farmer can usually put it back without disturbing the course below. Repair takes longer once roots have found their way into the heart of the wall.

Dear Mara, the parcel reached me on Friday afternoon while I was clearing the spare room. I recognized the writing on the brown paper before I saw the return address. The blue jug is exactly as I remember it, including the faint mark under the handle. I put it on the sill with a handful of daisies from the garden. Thank you for thinking of me when you emptied the cottage. I have enclosed a picture of the kitchen as it looked on our last visit.

Visitors entering the gallery from the west stair will see a long table covered with sheets of colored glass. Stand near either end and look along the surface. At this angle a narrow band of gold appears to float above the table. Walk slowly toward the center and the band separates into several pale reflections. The artist arranged the lamps after sunset, when the light from the high windows was gone. Evening tickets are available at the desk on the ground floor.

We have moved the Tuesday produce market to the paved square behind the station while drainage work continues on Mill Road. All stalls will open at the usual hour. Please bring a sturdy bag for loose fruit and return empty crates to the collection point near the clock. A volunteer will be available to help anyone carrying heavy purchases to the bus stop. The bakery van will leave early this week to attend a school fair, so collect advance orders before noon.

A moth crossing the beam of a flashlight casts a much larger shadow when it flies close to the lamp. The same outline shrinks as the insect approaches the wall. A child can explore the effect indoors with a paper shape attached to a pencil. Put a sheet of white card at one end of a table and leave the light at the other. Move the pencil in equal steps and trace the shadow at each position. The change in size is greatest near the beginning.

On our second morning in the valley we woke to the sound of bells. Someone had opened the upper pasture and a line of cattle was passing just below the window. Their breath rose in little clouds that dissolved in the sunlight. By the time we had packed our blankets the last calf was already out of sight. We followed the tracks as far as the stream, crossed on a fallen trunk and took the steeper path through the birches.

The committee approved a trial extension of the evening bus route for twelve weeks. During the trial the last two services will continue past the college to the industrial estate. Drivers will record the number of passengers boarding and leaving at each additional stop. The transport office will publish totals at the end of each month and invite comments from shift workers. A decision on the permanent timetable is expected in late June, after the office has compared operating costs with fare receipts.

To save seeds from a ripe tomato, cut it across the middle and squeeze the pulp into a shallow jar. Add a little water and cover the opening with cloth. Stir once a day until the clear coating around the seeds begins to separate. Pour off the floating pulp, rinse the seeds in a fine sieve and spread them on a plate. Give them time to dry thoroughly before putting them in a paper envelope marked with the variety and the year.

The oldest photograph in the album shows six women standing outside a shop with striped awnings. A bicycle rests against the door and a small dog looks away from the camera. On the back someone has written the names in pencil, starting with the tallest woman at the left. The last name disappears under a patch of glue. A directory printed the following year lists a dressmaker at that address, which may explain the roll of fabric visible through the window.

For most of the match the visiting side struggled to keep the ball in play against a strong wind. After the break their captain moved a quick young player to the right wing and asked the midfield to pass along the ground. The change created two chances in as many minutes. The first shot struck a post. The second took a slight deflection and rolled under the goalkeeper, bringing the small crowd behind the net to its feet.

Sound travels through a railway tunnel by several paths. Some of the energy goes directly from the source to the listener, while the rest reaches the ear after bouncing off the lining. A short clap can therefore produce a tail of overlapping echoes. Curved surfaces may also concentrate sound in a narrow region. Engineers surveying an empty tunnel sometimes repeat the same measurement at several heights to see how strongly the result depends on the position of the microphone.

My grandfather repaired clocks at a bench in the front room. He kept the smallest screws in the lids of jam jars and laid a square of white cloth across his knees to catch anything that fell. When a clock was ready he would set it beside the radio and wait for the hour. Once the signal sounded, we were allowed to speak again. I still find myself listening for that brief series of notes whenever a room goes quiet.

Applications for a studio must include a short description of the proposed work and a list of equipment required. Shared space is available for printing, drawing and bookbinding. Residents have access to a storage locker and may reserve the large press for two afternoons a week. Please tell us in advance if you need a bench with an adjustable height. Successful applicants will receive a floor plan and an invitation to meet the workshop staff before the first day of the residency.

The ridge looked close from the beach, yet the walk took almost three hours. Loose gravel slowed us on the lower slope and a thick bank of mist hid the cairns above it. We stopped for lunch in the shelter of a boulder. As we were folding the map a patch of clear sky opened to the south. For a few seconds we could see the whole chain of islands and a white wake curving away from the smallest one.
"""
SQL = """
WITH bins AS (
    SELECT product_id, rack, SUM(units) AS remaining
    FROM movements
    WHERE booked_on <= DATE '2024-04-30'
    GROUP BY product_id, rack
)
SELECT p.sku, b.rack, b.remaining, p.reorder_point
FROM products AS p
JOIN bins AS b USING (product_id)
WHERE b.remaining BETWEEN 1 AND p.reorder_point
ORDER BY b.remaining ASC, p.sku, b.rack;

CREATE TABLE exhibitions (
    exhibit_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    gallery_code VARCHAR(12) NOT NULL REFERENCES galleries(code),
    title TEXT NOT NULL,
    opens DATE NOT NULL,
    closes DATE NOT NULL,
    CONSTRAINT valid_interval CHECK (opens <= closes),
    UNIQUE (gallery_code, opens, title)
);
CREATE INDEX exhibitions_by_date ON exhibitions (opens, closes)
    INCLUDE (gallery_code);

BEGIN;
INSERT INTO daily_totals (station, day, hits)
SELECT station, logged_at::date, COUNT(*)
FROM entries
WHERE logged_at >= current_date - INTERVAL '2 days'
GROUP BY station, logged_at::date
ON CONFLICT (station, day) DO UPDATE
SET hits = EXCLUDED.hits;
DELETE FROM entries WHERE logged_at < current_date - INTERVAL '90 days';
COMMIT;

WITH RECURSIVE ancestry AS (
    SELECT id, parent, 0 AS depth, ARRAY[id] AS path
    FROM folders WHERE id = 17
    UNION ALL
    SELECT f.id, f.parent, a.depth + 1, a.path || f.id
    FROM ancestry a JOIN folders f ON f.id = a.parent
    WHERE NOT (f.id = ANY(a.path))
)
SELECT id, depth FROM ancestry ORDER BY depth DESC;

SELECT m.student_id, m.course_id, m.score,
       ROUND(AVG(m.score) OVER department_window, 2) AS department_average,
       RANK() OVER (PARTITION BY m.course_id ORDER BY m.score DESC) AS place
FROM marks m JOIN courses c ON c.id = m.course_id
WHERE m.term = 'autumn' AND m.score IS NOT NULL
WINDOW department_window AS (PARTITION BY c.department)
ORDER BY m.course_id, place;

CREATE VIEW available_cabins AS
SELECT c.name, r.site, c.beds, r.nightly_price
FROM cabins c
JOIN rates r ON c.id = r.cabin_id AND current_date BETWEEN r.starts AND r.ends
WHERE NOT EXISTS (
    SELECT 1 FROM reservations b
    WHERE b.cabin_id = c.id
      AND b.cancelled_at IS NULL
      AND b.arrival <= current_date AND b.departure > current_date
);

SELECT date_trunc('month', billed_at) AS month,
       COUNT(*) FILTER (WHERE status = 'paid') AS paid,
       COUNT(*) FILTER (WHERE status = 'late') AS overdue,
       COALESCE(SUM(amount) FILTER (WHERE refunded_at IS NULL), 0) AS net
FROM invoices
WHERE currency = 'EUR' AND billed_at IS NOT NULL
GROUP BY 1 ORDER BY 1 DESC LIMIT 18;

UPDATE subscriptions AS s
SET valid_until = x.latest, renewed = TRUE
FROM (
    SELECT member_id, MAX(paid_until) AS latest
    FROM receipts
    WHERE reversed = FALSE
    GROUP BY member_id
) AS x
WHERE x.member_id = s.member_id
  AND (s.valid_until IS NULL OR s.valid_until < x.latest)
RETURNING s.member_id, s.valid_until;

WITH months AS (
    SELECT generate_series(DATE '2023-01-01', DATE '2023-12-01',
                           INTERVAL '1 month') AS start_date
)
SELECT m.start_date, COUNT(v.id) AS visits
FROM months m LEFT JOIN visits v
  ON v.arrival >= m.start_date AND v.arrival < m.start_date + INTERVAL '1 month'
GROUP BY m.start_date ORDER BY m.start_date;

SELECT e.event_id, e.payload ->> 'source' AS origin,
       tag.value AS label, COUNT(*) OVER (PARTITION BY tag.value) AS uses
FROM events AS e
CROSS JOIN LATERAL jsonb_array_elements_text(e.payload -> 'tags') AS tag(value)
WHERE e.payload ? 'tags' AND length(tag.value) > 2
ORDER BY label, e.event_id
FETCH FIRST 100 ROWS ONLY;

WITH candidates AS (
    SELECT task_id FROM queue
    WHERE owner IS NULL AND ready_after <= now()
    ORDER BY priority DESC, created_at ASC
    FOR UPDATE SKIP LOCKED
    LIMIT 5
)
UPDATE queue SET owner = 'worker_a', claimed_at = now()
WHERE task_id IN (SELECT task_id FROM candidates)
RETURNING task_id, priority, description;

SELECT route_number, direction, stop_sequence, stop_name,
       LEAD(stop_name) OVER w AS next_stop,
       distance_km - LAG(distance_km) OVER w AS segment_length
FROM timetable
WHERE service_day IN ('weekday', 'daily')
WINDOW w AS (
    PARTITION BY route_number, direction, journey_id
    ORDER BY stop_sequence
)
ORDER BY route_number, direction, journey_id, stop_sequence;

CREATE MATERIALIZED VIEW supplier_mix AS
SELECT s.region, s.name, COUNT(DISTINCT l.item_id) AS assortment,
       SUM(l.quantity * l.cost) AS value
FROM suppliers s JOIN line_items l ON s.id = l.supplier
GROUP BY GROUPING SETS ((s.region, s.name), (s.region), ());
CREATE INDEX supplier_mix_region ON supplier_mix(region);
REFRESH MATERIALIZED VIEW supplier_mix;

SELECT a.school, a.year, a.participants, b.participants AS previous,
       100.0 * (a.participants - b.participants) / NULLIF(b.participants, 0) AS growth
FROM attendance a
LEFT JOIN attendance b ON a.school = b.school AND a.year = b.year + 1
WHERE a.year >= 2019 AND a.participants IS NOT NULL
ORDER BY a.school, a.year;

WITH picked AS (
    SELECT DISTINCT ON (animal_id) animal_id, observed_at, latitude, longitude
    FROM sightings
    WHERE confirmed AND latitude BETWEEN -90 AND 90
    ORDER BY animal_id, observed_at DESC, id DESC
)
SELECT a.species, p.observed_at, p.latitude, p.longitude
FROM animals a LEFT JOIN picked p ON p.animal_id = a.id
WHERE a.released_at IS NOT NULL;

SELECT COALESCE(a.code, b.code) AS district,
       CASE WHEN a.code IS NULL THEN 'added'
            WHEN b.code IS NULL THEN 'removed'
            ELSE 'retained' END AS change
FROM district_map_2023 a
FULL OUTER JOIN district_map_2024 b ON a.code = b.code
WHERE a.boundary IS DISTINCT FROM b.boundary
ORDER BY district;
"""
RUST = """
pub fn longest_streak(flags: &[bool]) -> usize {
    let mut longest = 0;
    let mut current = 0;
    for &active in flags {
        if active {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    longest
}

#[derive(Debug, Clone, PartialEq)]
pub enum Field<'a> {
    Blank,
    Comment(&'a str),
    Value(&'a str, &'a str),
}
pub fn classify(line: &str) -> Option<Field<'_>> {
    match line.trim() {
        "" => Some(Field::Blank),
        s if s.starts_with('#') => Some(Field::Comment(&s[1..])),
        s => s.split_once(':').map(|(a, b)| Field::Value(a.trim(), b.trim())),
    }
}

use std::collections::BTreeMap;
pub fn histogram<'a>(items: impl Iterator<Item = &'a str>) -> BTreeMap<char, usize> {
    let mut counts = BTreeMap::new();
    for name in items {
        if let Some(letter) = name.chars().find(|c| c.is_alphabetic()) {
            *counts.entry(letter.to_ascii_uppercase()).or_default() += 1;
        }
    }
    counts
}

use std::io::{self, Write};
struct Record {
    key: String,
    count: u32,
}
impl Record {
    fn write_to<W: Write>(&self, mut out: W) -> io::Result<()> {
        let bytes = self.key.as_bytes();
        out.write_all(&(bytes.len() as u64).to_be_bytes())?;
        out.write_all(bytes)?;
        out.write_all(&self.count.to_be_bytes())
    }
}

pub struct Cursor<T> {
    values: Vec<T>,
    position: usize,
}
impl<T> Cursor<T> {
    pub fn advance(&mut self) -> Option<&T> {
        let item = self.values.get(self.position)?;
        self.position += 1;
        Some(item)
    }
    pub fn rewind(&mut self, distance: usize) {
        self.position = self.position.saturating_sub(distance);
    }
}

#[derive(Copy, Clone)]
struct Point(f64, f64);
impl std::ops::Add for Point {
    type Output = Point;
    fn add(self, other: Self) -> Self {
        Point(self.0 + other.0, self.1 + other.1)
    }
}
fn centroid(points: &[Point]) -> Option<Point> {
    let n = points.len() as f64;
    let sum = points.iter().copied().reduce(|a, b| a + b)?;
    Some(Point(sum.0 / n, sum.1 / n))
}

fn merge_sorted(left: &[u16], right: &[u16]) -> Vec<u16> {
    let mut a = left.iter().peekable();
    let mut b = right.iter().peekable();
    let mut out = Vec::with_capacity(left.len() + right.len());
    while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
        out.push(*if x <= y { a.next() } else { b.next() }.unwrap());
    }
    out.extend(a.chain(b).copied());
    out
}

pub trait Estimate {
    fn cost(&self) -> u64;
}
impl<T: Estimate> Estimate for Vec<T> {
    fn cost(&self) -> u64 {
        self.iter().fold(0, |total, item| total.saturating_add(item.cost()))
    }
}
pub fn fits<T: Estimate>(item: &T, budget: u64) -> Result<u64, u64> {
    let used = item.cost();
    budget.checked_sub(used).ok_or_else(|| used - budget)
}

use std::path::{Path, PathBuf};
pub fn image_paths(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut entries = Vec::new();
    for result in root.read_dir()? {
        let item = result?;
        let path = item.path();
        if item.file_type()?.is_file() && path.extension().is_some_and(|ext| ext == "png") {
            entries.push(path);
        }
    }
    entries.sort();
    Ok(entries)
}

struct Powers {
    next: Option<u32>,
    factor: u32,
}
impl Iterator for Powers {
    type Item = u32;
    fn next(&mut self) -> Option<Self::Item> {
        let value = self.next?;
        self.next = value.checked_mul(self.factor);
        Some(value)
    }
}
fn powers_of_three() -> Powers {
    Powers { next: Some(1), factor: 3 }
}

fn parse_rgb(value: &str) -> Option<[u8; 3]> {
    let body = value.strip_prefix('#')?;
    if body.len() != 6 || !body.is_ascii() {
        return None;
    }
    let mut rgb = [0; 3];
    for (i, slot) in rgb.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&body[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(rgb)
}

use std::sync::{Arc, Mutex};
#[derive(Clone, Default)]
struct Mailbox(Arc<Mutex<Vec<String>>>);
impl Mailbox {
    fn post(&self, message: String) {
        let mut guard = self.0.lock().expect("mailbox poisoned");
        guard.push(message);
    }
    fn drain(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

pub fn mirror_rows<T>(pixels: &mut [T], width: usize) -> bool {
    if width == 0 || pixels.len() % width != 0 {
        return false;
    }
    for row in pixels.chunks_exact_mut(width) {
        for col in 0..width / 2 {
            row.swap(col, width - col - 1);
        }
    }
    true
}

use std::time::{Duration, Instant};
pub struct Deadline(Instant);
impl Deadline {
    pub fn after(delay: Duration) -> Option<Self> {
        Instant::now().checked_add(delay).map(Self)
    }
    pub fn remaining(&self) -> Duration {
        self.0.saturating_duration_since(Instant::now())
    }
    pub fn expired(&self) -> bool {
        self.remaining().is_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_buffer_has_no_fields() {
        let parsed = decode(&[]).expect("empty record");
        assert_eq!(parsed.fields.len(), 0);
    }
    #[test]
    fn rejects_short_header() {
        for len in 1..8 {
            let data = vec![0xff; len];
            assert!(matches!(decode(&data), Err(Error::Incomplete)));
        }
    }
}

pub fn compress_runs(data: &[u8]) -> Vec<(u8, usize)> {
    let mut runs = Vec::new();
    let mut rest = data;
    while let Some(&first) = rest.first() {
        let count = rest.iter().take_while(|&&byte| byte == first).count();
        runs.push((first, count));
        rest = &rest[count..];
    }
    runs
}
"""
PYTHON = """
from collections import deque
def rolling_average(values, window):
    if window < 1:
        raise ValueError("window must be positive")
    buffer = deque()
    total = 0.0
    for value in values:
        buffer.append(value)
        total += value
        if len(buffer) > window:
            total -= buffer.popleft()
        if len(buffer) == window:
            yield total / window

import csv
from decimal import Decimal
def totals_by_city(stream):
    result = {}
    for row in csv.DictReader(stream):
        city = row["city"].strip().casefold()
        if not city:
            continue
        amount = Decimal(row["subtotal"]) + Decimal(row["tax"])
        result[city] = result.get(city, Decimal(0)) + amount
    return sorted(result.items(), key=lambda pair: (-pair[1], pair[0]))

from contextlib import contextmanager
@contextmanager
def temporary_value(mapping, key, value):
    missing = object()
    original = mapping.get(key, missing)
    mapping[key] = value
    try:
        yield mapping
    finally:
        if original is missing:
            mapping.pop(key, None)
        else:
            mapping[key] = original

class TicketBook:
    def __init__(self, seats):
        self.free = set(seats)
        self.issued = {}
    def reserve(self, customer):
        if customer in self.issued:
            return self.issued[customer]
        if not self.free:
            raise LookupError("sold out")
        seat = min(self.free)
        self.free.remove(seat)
        self.issued[customer] = seat
        return seat

import re
def natural_key(title):
    parts = re.split(r"([0-9]+)", title.casefold())
    return tuple((0, int(p)) if p.isdecimal() else (1, p) for p in parts)
def ordered_labels(rows):
    groups = {}
    for label, item in rows:
        groups.setdefault(label, []).append(item)
    for label in sorted(groups, key=natural_key):
        yield label, tuple(groups[label])

from functools import lru_cache
@lru_cache(maxsize=1024)
def routes(row, col, blocked):
    if row < 0 or col < 0 or (row, col) in blocked:
        return 0
    if row == col == 0:
        return 1
    return routes(row - 1, col, blocked) + routes(row, col - 1, blocked)

from datetime import timedelta
def open_days(start, end, holidays):
    current = start
    while current <= end:
        if current.weekday() < 5 and current not in holidays:
            yield current
        current += timedelta(days=1)
def work_hours(start, end, holidays):
    days = open_days(start, end, set(holidays))
    return sum(6 if day.weekday() == 4 else 8 for day in days)

from dataclasses import dataclass
@dataclass(frozen=True)
class Interval:
    start: int
    stop: int
    def __post_init__(self):
        if self.stop < self.start:
            raise ValueError("inverted interval")
    def intersect(self, other):
        lo, hi = max(self.start, other.start), min(self.stop, other.stop)
        return Interval(lo, hi) if lo < hi else None

import math
def normalize_log_weights(values):
    if not values:
        return []
    offset = max(values)
    if not math.isfinite(offset):
        raise ValueError("maximum must be finite")
    weights = [math.exp(x - offset) for x in values]
    denominator = math.fsum(weights)
    return [weight / denominator for weight in weights]

def flatten_dict(tree, prefix=()):
    for name, child in tree.items():
        path = prefix + (name,)
        if isinstance(child, dict):
            yield from flatten_dict(child, path)
        else:
            yield path, child
def public_entries(data):
    return {".".join(k): v for k, v in flatten_dict(data)
            if not any(part.startswith("_") for part in k)}

import itertools
def pair_rounds(players):
    players = list(players)
    if len(players) % 2:
        players.append(None)
    for _ in range(len(players) - 1):
        half = len(players) // 2
        pairs = zip(players[:half], reversed(players[half:]))
        yield [(a, b) for a, b in pairs if None not in (a, b)]
        players.insert(1, players.pop())

from pathlib import Path
def discover_notes(directory):
    root = Path(directory)
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        with path.open(encoding="utf8") as stream:
            title = next((s[2:].strip() for s in stream if s.startswith("# ")), None)
        yield relative, title or path.stem

import unittest
class ParserTests(unittest.TestCase):
    def test_limits(self):
        for value in ("", "-1", "3.2", "none"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_limit(value)
    def test_integer(self):
        self.assertEqual(parse_limit(" 42 "), 42)
        self.assertIsInstance(parse_limit("0"), int)

from collections import Counter
def common_terms(pages, threshold):
    counts = Counter()
    for page in pages:
        terms = {word.strip(",.?!").lower() for word in page.split()}
        counts.update(terms - {""})
    return [term for term, count in counts.most_common()
            if count >= threshold and len(term) > 2]

def transpose_sparse(entries, shape):
    rows, cols = shape
    out = {}
    for (i, j), value in entries.items():
        if not (0 <= i < rows and 0 <= j < cols):
            raise IndexError((i, j))
        if value != 0:
            out[j, i] = value
    return out, (cols, rows)

import asyncio
async def fetch_many(client, urls, limit=4):
    if limit <= 0:
        raise ValueError(limit)
    capacity = asyncio.Semaphore(limit)
    async def one(url):
        async with capacity:
            response = await client.get(url)
            return response.status, await response.text()
    return await asyncio.gather(*(one(url) for url in urls))
"""
E={d:t.strip().split("\n\n") for d,t in dict(prose=PROSE,sql=SQL,rust=RUST,python=PYTHON).items()}


def documents():
    return {f"{d}/{i:02d}":v for d,items in E.items() for i,v in enumerate(items)}
