"""Seeded edit and novel completion requests. Targets never enter the decoder."""
import random

SEED=172004
SYSTEM=("You are editing production source code. Return only the complete requested function as raw code. "
        "No Markdown, explanations, tests or surrounding module. Preserve the existing formatting and all "
        "unaffected lines when editing.")
# Language, task, original source, exact local replacements, human edit request.
# @N and @M are replaced by independent numeric settings before prompts are rendered.
EDITS=[
("python","retry","""def retry_delay(attempt, jitter=0):
    if attempt < 0:
        raise ValueError("negative attempt")
    base = 2 ** min(attempt, 10)
    return min(base + jitter, @N)""",[("jitter=0","jitter=1"),("@N)","@M)")],
"Set the default jitter to 1 and increase the delay ceiling to @M."),
("rust","batch","""pub fn batch_count(items: usize) -> usize {
    if items == 0 {
        return 0;
    }
    let full = items / @N;
    let extra = usize::from(items % @N != 0);
    full + extra
}""",[("@N","@M")],"Change the batch size from @N to @M everywhere."),
("python","headers","""def prepare_headers(headers):
    result = {}
    for key, value in headers.items():
        name = key.strip().lower()
        if not name or value is None:
            continue
        result[name] = str(value)[:@N]
    return result""",[("lower()","upper()"),("str(value)","str(value).strip()"),("@N","@M")],
"Uppercase header names instead of lowercasing them. Strip the string value before slicing and raise the slice limit to @M."),
("rust","quota","""pub fn remaining_quota(used: u32, reserved: u32) -> u32 {
    let capacity = @N_u32;
    let total = used + reserved;
    if total >= capacity {
        return 0;
    }
    capacity - total
}""",[("@N","@M"),("used + reserved","used.saturating_add(reserved)")],
"Raise capacity to @M, preserving the literal suffix. Make the addition of reserved saturating."),
("python","filter","""def recent_events(events, now):
    cutoff = now - @N
    selected = []
    for event in events:
        timestamp = event.get("time")
        if timestamp is None:
            continue
        if cutoff < timestamp <= now:
            selected.append(event)
    selected.sort(key=lambda item: item["time"])
    return selected""",[("@N","@M"),("cutoff < timestamp","cutoff <= timestamp"),('item["time"])','item["time"], reverse=True)')],
"Extend the time window to @M and include events exactly at the cutoff. Pass reverse=True to sort newest first."),
("rust","search","""pub fn first_alert(values: &[i32]) -> Option<usize> {
    for (index, value) in values.iter().enumerate() {
        if *value > @N {
            return Some(index);
        }
    }
    None
}""",[("> @N",">= @M")],"Trigger at or above @M instead of strictly above @N."),
("python","report","""def build_report(rows, limit=@N):
    counts = {}
    skipped = 0
    for row in rows:
        if row.get("deleted"):
            skipped += 1
            continue
        category = row.get("category", "unknown")
        counts[category] = counts.get(category, 0) + 1
    ordered = sorted(counts.items(), key=lambda pair: -pair[1])
    return {"counts": ordered[:limit], "skipped": skipped}""",[("@N","@M"),('"unknown"','"other"'),("-pair[1]","(-pair[1], pair[0])")],
"Set the default limit to @M. Use other for missing categories. Break count ties alphabetically by adding pair[0] as a second sort key."),
("rust","scalar","""pub fn normalize_reading(raw: i64, offset: i64) -> i64 {
    let corrected = raw.saturating_sub(offset);
    let floor = -@N;
    let ceiling = @N;
    corrected.clamp(floor, ceiling)
}""",[("@N","@M")],"Expand the symmetric clamp bounds from plus/minus @N to plus/minus @M."),
("python","validation","""def validate_name(name):
    if not isinstance(name, str):
        raise TypeError("expected a string")
    value = name.strip()
    if not value:
        raise ValueError("missing name")
    if len(value) > @N:
        raise ValueError("name too long")
    return value""",[("value = name.strip()","value = name.strip().casefold()"),("@N","@M")],
"Apply casefold() immediately after strip(). Permit normalized names up to @M characters."),
("rust","bytes","""pub fn read_tag(input: &[u8]) -> Option<u16> {
    if input.len() < 2 {
        return None;
    }
    let tag = u16::from_be_bytes([input[0], input[1]]);
    if tag < @N {
        return None;
    }
    Some(tag)
}""",[("from_be_bytes","from_le_bytes"),("< @N","<= @M")],
"Decode the tag as little-endian. Reject tag values less than or equal to @M."),
("python","groups","""def chunk_lines(lines):
    batch = []
    for line in lines:
        value = line.rstrip()
        if not value:
            continue
        batch.append(value)
        if len(batch) == @N:
            yield batch
            batch = []
    if batch:
        yield batch""",[("line.rstrip()","line.strip()"),("@N","@M")],
"Strip both ends of every line and yield a full batch every @M entries."),
("rust","totals","""pub fn capped_total(values: &[u32]) -> u32 {
    let mut total = 0_u32;
    for &value in values {
        total = total.saturating_add(value);
        if total > @N {
            return @N;
        }
    }
    total
}""",[("        total =","        if value == 0 {\n            continue;\n        }\n        total ="),("@N","@M")],
"Add an explicit if value == 0 block at the start of the loop with continue; on its own indented line. Raise both uses of the ceiling to @M.")]
NOVEL=[
("rust","runs","pub fn longest_run(values: &[i32]) -> usize","Return the longest contiguous run of values strictly below @N, or zero."),
("python","counters","def common_tags(rows):","Return the @N most common nonempty lowercase tags from the rows, each row a dictionary with a tags list. Break ties lexicographically."),
("rust","prefix","pub fn first_full(chunks: &[usize]) -> Option<usize>","Find the first index where the cumulative number of bytes reaches @N, without overflowing."),
("python","padding","def pad_groups(values):","Yield consecutive tuples of @N entries from an iterable, padding the final tuple with None if necessary."),
("python","ranking","def rank_names(names):","Return the first @N unique nonempty names ordered by length and then alphabetically after stripping whitespace."),
("rust","windows","pub fn best_window(data: &[u8]) -> Option<u64>","Return the largest sum of @N consecutive bytes or None if the slice is too short."),
("python","decode","def decode_rows(lines):","Return integers parsed from lines, skipping blank or invalid lines and rejecting values outside the inclusive range 0 to @N."),
("rust","distinct","pub fn count_unique(data: &[u16]) -> usize","Count distinct entries greater than @N without mutating data. Use no imports.")]


def cases():
    rng=random.Random(SEED)
    edits=[]
    novel=[]
    for idx,(lang,key,source,replacements,request) in enumerate(EDITS):
        for rep in range(8):
            n=11+rep*8+rng.randrange(7)
            m=n+30+rng.randrange(23)
            fill=lambda s:s.replace("@N",str(n)).replace("@M",str(m))
            target=source
            for old,new in replacements:
                if old not in target:
                    raise ValueError(key)
                target=target.replace(old,new)
            prompt=f"Edit the following {lang} function. {fill(request)}\n\n{fill(source)}"
            edits.append(dict(id=f"edit-{key}-{rep}",family=key,language=lang,kind="edit",user=prompt,
                              source=fill(source),target=fill(target)))
    for lang,key,sig,request in NOVEL:
        for rep in range(6):
            n=4+rep*5+rng.randrange(5)
            prompt=f"Implement this {lang} function from scratch. {request.replace('@N',str(n))}\n\n{sig}"
            novel.append(dict(id=f"new-{key}-{rep}",family=key,language=lang,kind="novel",user=prompt,source=sig,target=None))
    return edits,novel


def schedule():
    edits,novel=cases()
    rng=random.Random(SEED+1)
    # Each mixed batch has three unrelated edits and one new task. Rotate the novel lane.
    def shuffled(dataset):
        return rng.sample(dataset,len(dataset))
    jobs=[]
    for rep in range(6):
        e=shuffled([t for t in edits if t["id"].endswith(f"-{rep}")])
        n=shuffled([t for t in novel if t["id"].endswith(f"-{rep}")])
        for i in range(4):
            block=e[3*i:3*i+3]
            block.insert(i,n[i])
            jobs.append(("mixed4",block))
        jobs.append(("novel4",n[4:]))
    for rep in (6,7):
        e=shuffled([t for t in edits if t["id"].endswith(f"-{rep}")])
        jobs.extend(("edit4",e[i:i+4]) for i in range(0,len(e),4))
    jobs.extend((t["kind"]+"1",[t]) for t in edits+novel if t["id"].endswith("-0"))
    rng.shuffle(jobs)
    counter={}
    for group,rows in jobs:
        turn=counter.setdefault(group,0)
        counter[group]+=1
        yield group,rows,(["ar","lookup"] if turn%2==0 else ["lookup","ar"])
