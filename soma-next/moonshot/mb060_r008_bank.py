"""Two SQL calibration additions and a wholly separate D panel. Plain text only."""
SQL={
"A":"""SELECT o.zone, AVG(o.weight_kg) AS average_weight
FROM outbound_parcels o
WHERE o.label_printed = TRUE
GROUP BY o.zone;

CREATE TABLE lanes (
    code VARCHAR(12) PRIMARY KEY,
    description VARCHAR(160) NOT NULL,
    enabled BOOLEAN DEFAULT TRUE
);""",
"B":"""SELECT a.alias, b.branch_name
FROM authors a
LEFT JOIN branches b ON a.branch_id = b.id
ORDER BY a.alias;

UPDATE tickets
SET state = 'expired', updated_at = CURRENT_TIMESTAMP
WHERE expires_at < CURRENT_TIMESTAMP AND state = 'pending';"""}
D={
"sql":{
"flights":"""SELECT f.origin, f.destination, COUNT(*) AS departures
FROM flights f
WHERE f.cancelled = FALSE
  AND f.departed_at >= DATE '2025-02-01'
  AND f.departed_at < DATE '2025-03-01'
GROUP BY f.origin, f.destination
HAVING COUNT(*) >= 3;""",
"consecutive":"""WITH series AS (
    SELECT meter_id, measured_at, reading,
           LAG(reading) OVER (PARTITION BY meter_id ORDER BY measured_at) AS prior
    FROM meter_readings
)
SELECT meter_id, measured_at, reading - prior AS usage_delta
FROM series WHERE prior IS NOT NULL;""",
"coaches":"""SELECT t.team_name, c.last_name, c.first_name
FROM teams t
JOIN coaches c ON c.coach_id = t.head_coach
WHERE t.division IN ('north', 'east')
ORDER BY t.team_name ASC;""",
"devices":"""CREATE TABLE device_keys (
    serial_number TEXT NOT NULL,
    key_version INTEGER NOT NULL CHECK (key_version > 0),
    issued_on DATE NOT NULL DEFAULT CURRENT_DATE,
    revoked_on DATE,
    UNIQUE (serial_number, key_version)
);""",
"restock":"""UPDATE inventory
SET available = available + incoming,
    incoming = 0
WHERE warehouse = 'west'
  AND incoming > 0
  AND last_audit IS NOT NULL
RETURNING product_code, available;""",
"releases":"""SELECT p.package_name, p.maintainer
FROM packages p
WHERE EXISTS (
    SELECT 1 FROM releases r
    WHERE r.package_id = p.id
      AND r.published_at >= CURRENT_DATE - INTERVAL '90 days'
);"""},
"rust":{
"index":"""pub fn index_last(items: &[String], key: &str) -> Option<usize> {
    items.iter().rposition(|s| s.as_str() == key)
}""",
"status":"""#[derive(Debug, Clone, Copy, PartialEq)]
enum Connection { Open, Closing, Closed }

fn can_send(state: Connection, queued: usize) -> bool {
    matches!(state, Connection::Open) && queued < 128
}""",
"bounds":"""use std::ops::Range;

fn clamp_range(range: Range<usize>, limit: usize) -> Range<usize> {
    let end = range.end.min(limit);
    range.start.min(end)..end
}""",
"mul":"""fn product_of_nonzero(xs: &[i64]) -> Option<i64> {
    let mut value = 1_i64;
    for &x in xs {
        if x != 0 {
            value = value.checked_mul(x)?;
        }
    }
    Some(value)
}""",
"format":"""use std::fmt;

struct Ticket(u32);
impl fmt::Display for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "T-{:06}", self.0)
    }
}""",
"word":"""pub fn lowercase_initial(input: &str) -> String {
    let mut chars = input.chars();
    match chars.next() {
        Some(c) => c.to_lowercase().chain(chars).collect(),
        None => String::new(),
    }
}"""},
"python":{
"mode":"""from collections import Counter

def most_frequent(words):
    counts = Counter(word.lower() for word in words)
    if not counts:
        return None
    return min(counts, key=lambda word: (-counts[word], word))""",
"finance":"""from decimal import Decimal

def subtotal(lines):
    total = Decimal("0")
    for quantity, price in lines:
        total += quantity * Decimal(price)
    return total.quantize(Decimal("0.01"))""",
"env":"""import os

def enabled_features():
    names = os.environ.get("FEATURES", "")
    return {part.strip().lower() for part in names.split(",") if part.strip()}""",
"prefix":"""def split_prefix(path, root):
    prefix = root.rstrip("/") + "/"
    if not path.startswith(prefix):
        raise ValueError("outside root")
    return path[len(prefix):]""",
"memo":"""class Queue:
    def __init__(self):
        self.items = []

    def drain(self):
        pending, self.items = self.items, []
        return pending
""",
"hash":"""import hashlib

def fingerprint(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8192), b""):
        digest.update(block)
    return digest.hexdigest()"""},
"prose":{
"mural":"For months a wooden fence had hidden the faded mural beside the station. When the last boards came down, the residents could see the restored colors for the first time. A small crowd gathered near the entrance to read the names painted along the bottom edge.",
"clinic":"The waiting room filled quickly on Monday morning. A nurse moved the chairs away from the radiator and opened a window. At the front desk a clerk handed each visitor a paper slip with a number and an estimate of the remaining wait.",
"package":"The box arrived with a dent in one corner and a ribbon of blue tape across the seam. Inside, a nest of shredded newspaper protected a ceramic bowl. A note wrapped around the base explained how to clean the glaze without scratching it.",
"snow":"Overnight snow had buried the trail markers and softened the outlines of the fallen logs. The hikers took turns walking at the front of the group. Breaking a path through the drifts was tiring work, especially on the steep section above the stream.",
"railcar":"Under the carriage the mechanic found a worn bearing and a loose metal cover. He marked both parts with yellow chalk before climbing out of the inspection pit. A second technician fetched the replacement assembly from a cabinet at the back of the shed.",
"migration":"The geese circled twice above the marsh before settling on a patch of open water. From the shelter near the reeds, two observers counted the arrivals in groups of ten. They compared their notebooks only after the last flock had disappeared behind the willows."}}


def test_documents():
    return {f"{k}/{n}":s for k,d in D.items() for n,s in d.items()}
