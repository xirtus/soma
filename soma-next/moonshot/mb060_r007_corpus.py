"""Frozen synthetic text. A/B fit only. C contains three seen domains and SQL transfer."""
A={
"rust":{
"limit":"""pub fn keep_small(values: &[i64], ceiling: i64) -> Vec<i64> {
    values.iter().copied().filter(|&n| n <= ceiling).collect()
}""",
"card":"""pub struct Card { id: u64, active: bool }
impl Card {
    pub fn deactivate(&mut self) -> bool {
        let previous = self.active;
        self.active = false;
        previous
    }
}"""},
"python":{
"config":"""def parse_settings(lines):
    options = {}
    for raw in lines:
        key, sep, value = raw.partition('=')
        if sep:
            options[key.strip()] = value.strip()
    return options""",
"spread":"""def spread(samples):
    if not samples:
        raise ValueError("no samples")
    return max(samples) - min(samples)"""},
"prose":{
"maple":"The maple tree beside the playground lost a large branch during the storm. A crew arrived early to clear the path and inspect the remaining limbs before the children came out for recess.",
"viola":"A musician adjusted the bridge on her viola and tuned each string with a small electronic meter. Before rehearsal she played a slow scale, listening for the faint vibration that had bothered her the previous evening."}}
B={
"rust":{
"badge":"""pub fn badge(code: Option<u16>) -> String {
    match code {
        Some(n) => format!("ID-{:04}", n),
        None => String::from("guest"),
    }
}""",
"range":"""fn checked_span(left: usize, right: usize) -> Option<usize> {
    let diff = right.checked_sub(left)?;
    diff.checked_add(1)
}"""},
"python":{
"fetch":"""from pathlib import Path

def collect_sizes(root):
    return sorted((p.name, p.stat().st_size) for p in Path(root).iterdir() if p.is_file())
""",
"delay":"""class Delay:
    def __init__(self, value):
        self.remaining = value

    def tick(self):
        self.remaining = max(0, self.remaining - 1)
        return self.remaining == 0"""},
"prose":{
"water":"The harbor pilot watched the colored markers slide past the starboard bow. By the time the freighter reached its berth, two tugboats had already moved into position to help guide it alongside the pier.",
"studio":"A potter pressed the damp clay against a sheet of coarse linen. When she lifted the fabric a fine pattern remained on the surface. She cut the slab into tiles and arranged them on a shelf to dry."}}
C={
"rust":{
"depot":"""use std::collections::HashMap;

pub fn invert(table: &HashMap<String, i32>) -> HashMap<i32, Vec<String>> {
    let mut groups = HashMap::new();
    for (label, &score) in table {
        groups.entry(score).or_insert_with(Vec::new).push(label.clone());
    }
    groups
}""",
"timer":"""use std::time::{Duration, Instant};

pub struct Deadline(Instant);
impl Deadline {
    pub fn after(wait: Duration) -> Self {
        Deadline(Instant::now() + wait)
    }
    pub fn expired(&self) -> bool {
        Instant::now() >= self.0
    }
}""",
"token":"""pub fn consume_token(input: &str) -> (&str, &str) {
    let start = input.trim_start();
    let end = start.find(char::is_whitespace).unwrap_or(start.len());
    start.split_at(end)
}""",
"slice":"""fn tail_sum(words: &[u16], offset: usize) -> Option<u64> {
    let tail = words.get(offset..)?;
    let mut result: u64 = 0;
    for word in tail {
        result += u64::from(*word);
    }
    Some(result)
}"""},
"python":{
"graph":"""from collections import deque

def reachable(graph, start):
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for child in graph.get(node, ()):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen""",
"sensor":"""import math

def normalize_point(x, y):
    distance = math.hypot(x, y)
    if distance == 0:
        return (0.0, 0.0)
    return x / distance, y / distance""",
"csv":"""import csv
from io import StringIO

def as_table(records, columns):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()""",
"span":"""def chunk_pairs(values):
    iterator = iter(values)
    for first in iterator:
        second = next(iterator, None)
        yield (first, second)
"""},
"prose":{
"archive":"The curator found a pencil sketch folded inside the back cover of the ledger. A penciled date in the corner matched the day the old clock tower opened. She placed the sheet in an envelope and added a short description to the collection record.",
"chess":"At the end of each round the players carried their score sheets to the desk near the entrance. A volunteer checked both signatures and pinned the results to a notice board. The next pairings appeared just before lunch.",
"hill":"Between the two ridges a thin bank of mist covered the valley floor. A cyclist paused at the summit to pull on a jacket. The road down to the village passed through three tunnels and a sharp bend beside an abandoned quarry.",
"oven":"When the oven reached the proper temperature, the baker slid the trays onto separate racks. Halfway through the bake she swapped their positions so the rolls would brown evenly. The first batch cooled on wire shelves by the window."},
"sql":{
"regions":"""SELECT c.region, COUNT(*) AS orders, SUM(o.value_cents) AS total
FROM customers AS c
INNER JOIN orders AS o ON c.id = o.customer_id
WHERE o.status = 'paid'
GROUP BY c.region
ORDER BY total DESC;""",
"sequence":"""WITH ranked AS (
    SELECT account_id, event_time, event_type,
           ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY event_time DESC) AS position
    FROM account_events
)
SELECT account_id, event_type
FROM ranked WHERE position = 1;""",
"missing":"""SELECT s.site_id, s.city
FROM sites AS s
WHERE NOT EXISTS (
    SELECT 1 FROM inspections AS i
    WHERE i.site_id = s.site_id
      AND i.completed_at IS NOT NULL
)
ORDER BY s.city, s.site_id;""",
"schema":"""CREATE TABLE reservations (
    room_id INTEGER NOT NULL,
    starts_at TIMESTAMP NOT NULL,
    ends_at TIMESTAMP NOT NULL,
    PRIMARY KEY (room_id, starts_at),
    CHECK (ends_at > starts_at)
);"""}}
SPLITS={"A":A,"B":B,"C":C}


def documents(split):
    return {domain+"/"+key:text for domain,items in SPLITS[split].items() for key,text in items.items()}


def check():
    seen=set()
    for split in SPLITS:
        for s in documents(split).values():
            cleaned="".join(s.split()).lower()
            if not cleaned or cleaned in seen:
                raise ValueError("duplicate text")
            seen.add(cleaned)
    if len(seen)!=28 or set(A)!=set(B) or set(C)-set(A)!={"sql"}:
        raise ValueError("coverage")
