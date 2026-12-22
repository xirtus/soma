"""Frozen public MB068_r006 evaluation inputs. No task answers or unit tests."""
RUST=[
("pub fn even_debt(xs: &[i32]) -> usize","Count the elements that are both negative and even."),
("pub fn gap(a: u32, b: u32) -> u32","Return the absolute difference, including at the limits of u32."),
("pub fn tag_tail(s: &str) -> Option<&str>","Return everything after the first colon. With no colon return None. Keep later colons and empty tails."),
("pub fn blocks(n: usize) -> usize","Return how many 24-item boxes are needed for n items, including a partial final box. Support usize::MAX without overflow."),
("pub fn first_echo(xs: &[u8]) -> Option<usize>","Find the index of the second member of the first equal adjacent pair. Use zero-based indices. If none, return None."),
("pub fn compress_marks(s: &str) -> String","Replace each nonempty run of exclamation marks with one exclamation mark. Preserve all other characters."),
("pub fn rotate_ids(xs: &[u16], k: usize) -> Vec<u16>","Return a copy cyclically rotated left by k positions. Allow k larger than the slice length and handle empty input."),
("pub fn streak(xs: &[i32]) -> usize","Return the length of the longest contiguous strictly increasing run. Return zero on empty input."),
("pub fn credit(xs: &[i32]) -> i64","These are successive signed changes to a balance. Return the smallest nonnegative starting balance that never lets the balance fall below zero. All cumulative values fit i64."),
("pub fn pack_bytes(xs: &[u8]) -> Vec<(u8, usize)>","Run-length encode consecutive equal bytes into (byte, count) in input order. Do not merge separated runs."),
("pub fn weighted(s: &str) -> u32","Ignore all but ASCII decimal digits. Multiply the first retained digit by 1, second by 2 and so on. Return the sum modulo 97. Input has at most 500 characters."),
("pub fn first_cover(xs: &[u8], goal: u32) -> Option<usize>","Return the shortest length of a contiguous slice summing to at least goal. Empty slices are allowed. Return None if impossible. The total fits u32.")]
MATH=[
"A binder has 17 blue sheets and 29 yellow sheets. Nine blue and six yellow sheets are removed. How many sheets remain?",
"A courier cycles 18 kilometers in 45 minutes at a constant speed. How many kilometers will the courier cycle in 80 minutes?",
"A rectangular garden is 13 meters by 8 meters. A path one meter wide runs just inside all four edges. What is the area of the path in square meters?",
"An archive holds 187 records. Each page can hold at most 14 records. How many unused spaces are on the last page if all previous pages are full?",
"An hourglass is turned over every 18 minutes and a bell rings every 24 minutes. They start together at noon. How many minutes later will they coincide for the first time?",
"A notebook price went up by 25 percent and then down by 20 percent. If the final price was 84 dollars, what was the original price in dollars?",
"Five different books stand in a line. Two specified books must be adjacent, in either order. How many arrangements are possible?",
"Count the integers from 1 through 90 inclusive divisible by 4 or by 9, but not by both.",
"A robot starts at coordinate 3. It performs the operation x becomes twice x minus 1 exactly five times. What is its final coordinate?",
"A box contains four distinct red tiles and five distinct green tiles. How many unordered sets of three tiles contain at least two red tiles?",
"A workshop makes stools with three legs and tables with four legs. It made 38 objects using exactly 137 legs. How many stools did it make?",
"A lock uses four digits, each chosen from 1 through 5. Adjacent digits must be different. The first digit must be 2 and the last must be 2. How many codes are possible?"]
FRESH={
"rust":{
"matrix":"""pub fn diagonal(rows: &[Vec<f64>]) -> Option<f64> {
    let mut total = 0.0;
    for (i, row) in rows.iter().enumerate() {
        total += row.get(i)?;
    }
    Some(total)
}""",
"entry":"""use std::collections::BTreeMap;
pub fn catalog(items: &[(String, u32)]) -> BTreeMap<&str, u64> {
    let mut result = BTreeMap::new();
    for (name, quantity) in items {
        *result.entry(name.as_str()).or_default() += u64::from(*quantity);
    }
    result
}""",
"bytes":"""pub fn unpack_word(input: &[u8]) -> Option<(u16, &[u8])> {
    let (word, tail) = input.split_at_checked(2)?;
    let n = u16::from_be_bytes([word[0], word[1]]);
    Some((n, tail))
}""",
"phase":"""#[derive(Debug, Clone, Copy)]
enum Phase { Idle, Working, Finished }
impl Phase {
    fn advance(self) -> Self {
        match self {
            Self::Idle => Self::Working,
            Self::Working | Self::Finished => Self::Finished,
        }
    }
}"""},
"python":{
"reader":"""import json
from pathlib import Path

def read_events(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
""",
"tree":"""def walk(tree, prefix=()):
    for key, value in tree.items():
        path = prefix + (key,)
        if isinstance(value, dict):
            yield from walk(value, path)
        else:
            yield path, value
""",
"memo":"""from functools import lru_cache

@lru_cache(maxsize=128)
def partitions(total, limit):
    if total == 0:
        return 1
    if total < 0 or limit == 0:
        return 0
    return partitions(total - limit, limit) + partitions(total, limit - 1)
""",
"events":"""from datetime import datetime, timezone

def seconds_since(start: datetime) -> float:
    if start.tzinfo is None:
        raise ValueError("expected an aware datetime")
    return (datetime.now(timezone.utc) - start).total_seconds()
"""},
"prose":{
"light":"In the darkroom, the technician placed a strip of paper under the enlarger. She covered part of it with a piece of card and moved the card a little after each exposure. The resulting bands of gray helped her choose a time for the final print.",
"rain":"The village collected rainwater in a stone cistern below the square. During a long dry spell, families arrived before dawn with buckets and waited for the caretaker to unlock the pump. Children marked the water level on the wall with a piece of chalk.",
"loom":"Before weaving the first row, the apprentice checked the tension of each thread on the loom. One loose strand could leave a visible gap in the cloth. She tied a small weight to the end and tried the shuttle again.",
"school":"When the school orchestra outgrew its rehearsal room, the conductor asked to use the gymnasium. The sound bounced off the bare walls, so the students hung thick blankets behind the brass section and moved the chairs closer together."}}


def cases():
    rust=[dict(id=f"r{i:02}",kind="rust",prompt=f"Implement `{sig}` in stable Rust. {question} "
          "Use only the standard library. Return the function in a single Rust code block, without tests.")
          for i,(sig,question) in enumerate(RUST)]
    math=[dict(id=f"m{i:02}",kind="math",prompt=text+r" End with your integer answer in \boxed{...}.")
          for i,text in enumerate(MATH)]
    return rust+math
