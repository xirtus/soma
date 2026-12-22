# SPDX-License-Identifier: Apache-2.0
"""Soma Clean Bench v1, dev split (public). Hand-written for Soma; not taken from any benchmark."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_spec import task  # noqa: E402

S = 'String::from'
TASKS = []
T = TASKS.append

T(task(
    "cb1-dev-01-digit-sum", "Digit sum in any base", "digit_sum",
    "pub fn digit_sum(n: u64, base: u32) -> u32",
    "Return the sum of the digits of `n` written in base `base` (2 to 36). The digits of 0 sum to 0.",
    """pub fn digit_sum(n: u64, base: u32) -> u32 {
    let b = base as u64;
    let mut n = n;
    let mut s = 0u32;
    while n > 0 {
        s += (n % b) as u32;
        n /= b;
    }
    s
}""",
    "(u64, u32)", "{f}(a.0, a.1)",
    [("(255, 16)", "30"), ("(10, 2)", "2"), ("(0, 10)", "0"), ("(35, 36)", "35")],
    ["digit_sum(255, 16) == 30", "digit_sum(10, 2) == 2", "digit_sum(0, 10) == 0"],
    ["(0, 2)", "(1, 2)", "(u64::MAX, 2)", "(u64::MAX, 36)", "(36, 36)", "(9, 10)", "(u64::MAX, 10)"],
    "(r.u64_any(), r.u32r(2, 36))",
    [("while n > 0", "while n > 1"), ("n /= b;", "n /= b + 1;"), ("s += (n % b) as u32;", "s += (n % b) as u32 % 10;")],
    101))

T(task(
    "cb1-dev-02-rle", "Run-length encode a string", "rle",
    "pub fn rle(s: &str) -> String",
    "Run-length encode `s`: each maximal run of the same character becomes the character followed by "
    "the run length in decimal, even when the length is 1. The empty string encodes to the empty string.",
    """pub fn rle(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        let mut j = i;
        while j < cs.len() && cs[j] == cs[i] {
            j += 1;
        }
        out.push(cs[i]);
        out.push_str(&(j - i).to_string());
        i = j;
    }
    out
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("aaabcc"),)', f'{S}("a3b1c2")'), (f'({S}(""),)', f'{S}("")'), (f'({S}("abab"),)', f'{S}("a1b1a1b1")')],
    ['rle("aaabcc") == "a3b1c2"', 'rle("abab") == "a1b1a1b1"', 'rle("") == ""'],
    [f'({S}(""),)', f'({S}("a"),)', f'({S}("zzzzzzzzzzzz"),)', f'({S}("ab"),)', f'({S}("aab"),)'],
    '(r.s(40, "aaab"),)',
    [("out.push_str(&(j - i).to_string());", "if j - i > 1 { out.push_str(&(j - i).to_string()); }"),
     ("(j - i).to_string()", "(j - i).min(9).to_string()")],
    102))

T(task(
    "cb1-dev-03-second-largest", "Second largest distinct value", "second_largest",
    "pub fn second_largest(xs: &[i32]) -> Option<i32>",
    "Return the second largest distinct value in `xs`, or `None` if there are fewer than two distinct values.",
    """pub fn second_largest(xs: &[i32]) -> Option<i32> {
    let mut v: Vec<i32> = xs.to_vec();
    v.sort();
    v.dedup();
    if v.len() < 2 {
        None
    } else {
        Some(v[v.len() - 2])
    }
}""",
    "(Vec<i32>,)", "{f}(&a.0)",
    [("(vec![3, 1, 3, 2],)", "Some(2)"), ("(vec![5, 5],)", "None"), ("(vec![],)", "None"), ("(vec![-1, -7],)", "Some(-7)")],
    ["second_largest(&[3, 1, 3, 2]) == Some(2)", "second_largest(&[5, 5]) == None", "second_largest(&[]) == None"],
    ["(vec![],)", "(vec![1],)", "(vec![i32::MIN, i32::MAX],)", "(vec![i32::MAX, i32::MAX, 0],)", "(vec![0, 0, 0, 0],)"],
    "(r.vec_i32(12, -5, 5),)",
    [("    v.dedup();\n", ""), ("Some(v[v.len() - 2])", "Some(v[v.len() - 1])"), ("if v.len() < 2", "if v.len() < 1")],
    103))

T(task(
    "cb1-dev-04-balanced", "Balanced brackets", "balanced",
    "pub fn balanced(s: &str) -> bool",
    "Return true when every `(`, `[` and `{` in `s` is closed by the matching bracket in the right order and "
    "no closing bracket appears without its opener. Every other character is ignored.",
    """pub fn balanced(s: &str) -> bool {
    let mut st: Vec<char> = Vec::new();
    for c in s.chars() {
        match c {
            '(' | '[' | '{' => st.push(c),
            ')' | ']' | '}' => {
                let want = match c { ')' => '(', ']' => '[', _ => '{' };
                if st.pop() != Some(want) {
                    return false;
                }
            }
            _ => {}
        }
    }
    st.is_empty()
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("a(b[c]{{d}})"),)', "true"), (f'({S}("(]"),)', "false"), (f'({S}(""),)', "true"), (f'({S}("(("),)', "false")],
    ['balanced("a(b[c]{d})") == true', 'balanced("(]") == false', 'balanced("((") == false'],
    [f'({S}(""),)', f'({S}(")"),)', f'({S}("("),)', f'({S}("([)]"),)', f'({S}("{{}}[]()"),)', f'({S}("x)y(z"),)'],
    '(r.s(14, "()[]{}x"),)',
    [("    st.is_empty()\n}", "    true\n}"), ("let want = match c { ')' => '(', ']' => '[', _ => '{' };", "let want = match c { ')' => '(', ']' => '[', _ => '(' };"),
     ("if st.pop() != Some(want) {", "if st.pop().is_none() {")],
    104))

T(task(
    "cb1-dev-05-rotate", "Rotate a vector left", "rotate_left",
    "pub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32>",
    "Return a copy of `xs` rotated left by `k` positions: the element at index `k % len` comes first. "
    "`k` may be larger than the length. An empty input gives an empty output.",
    """pub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32> {
    if xs.is_empty() {
        return Vec::new();
    }
    let k = k % xs.len();
    let mut out = xs[k..].to_vec();
    out.extend_from_slice(&xs[..k]);
    out
}""",
    "(Vec<i32>, usize)", "{f}(&a.0, a.1)",
    [("(vec![1, 2, 3, 4], 1)", "vec![2, 3, 4, 1]"), ("(vec![1, 2, 3], 5)", "vec![3, 1, 2]"), ("(vec![], 3)", "Vec::<i32>::new()")],
    ["rotate_left(&[1, 2, 3, 4], 1) == vec![2, 3, 4, 1]", "rotate_left(&[1, 2, 3], 5) == vec![3, 1, 2]"],
    ["(vec![], 0)", "(vec![7], 1000)", "(vec![1, 2], usize::MAX)", "(vec![1, 2, 3], 3)", "(vec![1, 2, 3], 0)"],
    "(r.vec_i32(9, -9, 9), r.usz(0, 25))",
    [("let k = k % xs.len();", "let k = k.min(xs.len());"), ("let mut out = xs[k..].to_vec();\n    out.extend_from_slice(&xs[..k]);",
                                                             "let mut out = xs[xs.len() - k..].to_vec();\n    out.extend_from_slice(&xs[..xs.len() - k]);")],
    105))

T(task(
    "cb1-dev-06-floor-mean", "Mean without overflow", "floor_mean",
    "pub fn floor_mean(xs: &[i64]) -> Option<i64>",
    "Return the arithmetic mean of `xs` rounded down (toward negative infinity), or `None` for an empty slice. "
    "The values can be as large as `i64` allows, so the sum may not fit in an `i64`; the mean always does.",
    """pub fn floor_mean(xs: &[i64]) -> Option<i64> {
    if xs.is_empty() {
        return None;
    }
    let s: i128 = xs.iter().map(|&x| x as i128).sum();
    Some(s.div_euclid(xs.len() as i128) as i64)
}""",
    "(Vec<i64>,)", "{f}(&a.0)",
    [("(vec![1, 2],)", "Some(1)"), ("(vec![-1, -2],)", "Some(-2)"), ("(vec![],)", "None"), ("(vec![i64::MAX, i64::MAX],)", "Some(i64::MAX)")],
    ["floor_mean(&[1, 2]) == Some(1)", "floor_mean(&[-1, -2]) == Some(-2)", "floor_mean(&[]) == None"],
    ["(vec![],)", "(vec![i64::MIN],)", "(vec![i64::MIN, i64::MIN, i64::MAX],)", "(vec![-3, 0],)", "(vec![i64::MAX, 1],)"],
    "{ let n = r.usz(0, 6); ((0..n).map(|_| r.i64_any()).collect::<Vec<i64>>(),) }",
    [("Some(s.div_euclid(xs.len() as i128) as i64)", "Some((s / xs.len() as i128) as i64)"),
     ("let s: i128 = xs.iter().map(|&x| x as i128).sum();", "let s: i128 = xs.iter().fold(0i64, |a, &x| a.wrapping_add(x)) as i128;")],
    106))

T(task(
    "cb1-dev-07-caesar", "Caesar shift", "caesar",
    "pub fn caesar(s: &str, shift: i32) -> String",
    "Shift every ASCII letter in `s` by `shift` places in the alphabet, wrapping around and keeping its case. "
    "`shift` may be negative or larger than 26. Every other character is unchanged.",
    """pub fn caesar(s: &str, shift: i32) -> String {
    let k = shift.rem_euclid(26) as u8;
    s.chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                (((c as u8 - b'a' + k) % 26) + b'a') as char
            } else if c.is_ascii_uppercase() {
                (((c as u8 - b'A' + k) % 26) + b'A') as char
            } else {
                c
            }
        })
        .collect()
}""",
    "(String, i32)", "{f}(&a.0, a.1)",
    [(f'({S}("abz"), 1)', f'{S}("bca")'), (f'({S}("Hi!"), -1)', f'{S}("Gh!")'), (f'({S}("x"), 52)', f'{S}("x")')],
    ['caesar("abz", 1) == "bca"', 'caesar("Hi!", -1) == "Gh!"', 'caesar("x", 52) == "x"'],
    [f'({S}(""), 0)', f'({S}("Zz"), i32::MIN)', f'({S}("Aa"), i32::MAX)', f'({S}("é-Q"), 3)'],
    '(r.s(16, "abcxyzABXYZ 9!é"), r.i32_any())',
    [("let k = shift.rem_euclid(26) as u8;", "let k = (shift % 26).unsigned_abs() as u8;"),
     ("} else if c.is_ascii_uppercase() {", "} else if false {")],
    107))

T(task(
    "cb1-dev-08-merge-intervals", "Merge overlapping intervals", "merge",
    "pub fn merge(v: &[(i32, i32)]) -> Vec<(i32, i32)>",
    "Each `(start, end)` is a closed interval with `start <= end`. Merge every pair of intervals that share at "
    "least one point, and return the result sorted by start. Intervals that only touch end-to-end with a gap of "
    "one, like (1, 2) and (3, 4), stay separate.",
    """pub fn merge(v: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut v = v.to_vec();
    v.sort();
    let mut out: Vec<(i32, i32)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = out.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        out.push((s, e));
    }
    out
}""",
    "(Vec<(i32, i32)>,)", "{f}(&a.0)",
    [("(vec![(5, 6), (1, 3), (2, 4)],)", "vec![(1, 4), (5, 6)]"), ("(vec![(1, 2), (3, 4)],)", "vec![(1, 2), (3, 4)]"),
     ("(vec![(1, 10), (2, 3)],)", "vec![(1, 10)]"), ("(vec![(1, 2), (2, 5)],)", "vec![(1, 5)]")],
    ["merge(&[(5, 6), (1, 3), (2, 4)]) == vec![(1, 4), (5, 6)]", "merge(&[(1, 2), (3, 4)]) == vec![(1, 2), (3, 4)]",
     "merge(&[(1, 10), (2, 3)]) == vec![(1, 10)]"],
    ["(vec![],)", "(vec![(i32::MIN, i32::MAX), (0, 0)],)", "(vec![(3, 3), (3, 3)],)", "(vec![(0, 0), (1, 1)],)"],
    "{ let n = r.usz(0, 7); ((0..n).map(|_| { let s = r.i32r(-10, 10); (s, s + r.i32r(0, 4)) }).collect::<Vec<_>>(),) }",
    [("if e > last.1 {", "if e > last.0 {"), ("if s <= last.1 {", "if s <= last.1 + 1 {"), ("if s <= last.1 {", "if s < last.1 {")],
    108))

T(task(
    "cb1-dev-09-parse-kv", "Parse key=value pairs", "parse_kv",
    "pub fn parse_kv(s: &str) -> Vec<(String, String)>",
    "`s` holds segments separated by `;`. A segment that contains `=` is a pair: the key is the text before the "
    "first `=` and the value the text after it, each with spaces and tabs trimmed from both ends. Skip segments "
    "without `=` and pairs whose trimmed key is empty. Keep the pairs in order, duplicates included.",
    """pub fn parse_kv(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for seg in s.split(';') {
        if let Some(i) = seg.find('=') {
            let k = seg[..i].trim_matches(|c| c == ' ' || c == '\\t');
            let v = seg[i + 1..].trim_matches(|c| c == ' ' || c == '\\t');
            if !k.is_empty() {
                out.push((k.to_string(), v.to_string()));
            }
        }
    }
    out
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("a=1; b = x=y ;;c"),)', f'vec![({S}("a"), {S}("1")), ({S}("b"), {S}("x=y"))]'),
     (f'({S}(" =3;k="),)', f'vec![({S}("k"), {S}(""))]')],
    ['parse_kv("a=1; b = x=y ;;c") == [("a", "1"), ("b", "x=y")]', 'parse_kv(" =3;k=") == [("k", "")]'],
    [f'({S}(""),)', f'({S}(";;;"),)', f'({S}("="),)', f'({S}("a=b=c"),)', f'({S}("\\tk\\t=\\tv\\t"),)', f'({S}("k=1;k=2"),)'],
    '(r.s(24, "ab=; \\t"),)',
    [("if !k.is_empty() {", "if true {"), ("let v = seg[i + 1..].trim_matches(|c| c == ' ' || c == '\\t');", "let v = seg[i + 1..].trim_matches(' ');"),
     ("if let Some(i) = seg.find('=') {", "if let Some(i) = seg.rfind('=') {")],
    109))

T(task(
    "cb1-dev-10-gcd-all", "GCD of a list", "gcd_all",
    "pub fn gcd_all(xs: &[u64]) -> u64",
    "Return the greatest common divisor of all values in `xs`. The GCD of an empty list is 0, and gcd(0, x) = x.",
    """pub fn gcd_all(xs: &[u64]) -> u64 {
    fn g(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { g(b, a % b) }
    }
    xs.iter().fold(0, |acc, &x| g(acc, x))
}""",
    "(Vec<u64>,)", "{f}(&a.0)",
    [("(vec![12, 18, 30],)", "6"), ("(vec![],)", "0"), ("(vec![0, 7],)", "7"), ("(vec![0, 0],)", "0")],
    ["gcd_all(&[12, 18, 30]) == 6", "gcd_all(&[]) == 0", "gcd_all(&[0, 7]) == 7"],
    ["(vec![u64::MAX, u64::MAX - 1],)", "(vec![u64::MAX],)", "(vec![1 << 63, 1 << 40],)", "(vec![0],)"],
    "{ let n = r.usz(0, 5); let m = r.u64_any() % 1000 + 1; ((0..n).map(|_| m * (r.next() % 50)).collect::<Vec<u64>>(),) }",
    [("xs.iter().fold(0, |acc, &x| g(acc, x))", "xs.iter().fold(1, |acc, &x| g(acc, x))"),
     ("if b == 0 { a } else { g(b, a % b) }", "if b == 0 || a == 0 { a } else { g(b, a % b) }")],
    110))

T(task(
    "cb1-dev-11-first-index", "First index in a sorted slice", "first_index",
    "pub fn first_index(xs: &[i32], t: i32) -> Option<usize>",
    "`xs` is sorted in ascending order and may contain duplicates. Return the smallest index `i` with "
    "`xs[i] == t`, or `None` if `t` is absent.",
    """pub fn first_index(xs: &[i32], t: i32) -> Option<usize> {
    let mut lo = 0usize;
    let mut hi = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] < t {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < xs.len() && xs[lo] == t { Some(lo) } else { None }
}""",
    "(Vec<i32>, i32)", "{f}(&a.0, a.1)",
    [("(vec![1, 2, 2, 2, 5], 2)", "Some(1)"), ("(vec![1, 3], 2)", "None"), ("(vec![], 0)", "None")],
    ["first_index(&[1, 2, 2, 2, 5], 2) == Some(1)", "first_index(&[1, 3], 2) == None"],
    ["(vec![], 1)", "(vec![5], 5)", "(vec![i32::MIN, i32::MIN], i32::MIN)", "(vec![0, i32::MAX], i32::MAX)", "(vec![3, 3, 3], 3)"],
    "{ let mut v = r.vec_i32(12, -4, 4); v.sort(); (v, r.i32r(-5, 5)) }",
    [("if xs[mid] < t {", "if xs[mid] <= t {"), ("if lo < xs.len() && xs[lo] == t { Some(lo) } else { None }",
                                                  "if lo < xs.len() { Some(lo) } else { None }")],
    111))

T(task(
    "cb1-dev-12-top-word", "Most frequent word", "top_word",
    "pub fn top_word(s: &str) -> Option<(String, usize)>",
    "Split `s` into words: maximal runs of ASCII letters; everything else separates words. Compare words "
    "case-insensitively and report them in lowercase. Return the most frequent word with its count; on a tie "
    "return the alphabetically smallest. Return `None` when there are no words.",
    """pub fn top_word(s: &str) -> Option<(String, usize)> {
    use std::collections::BTreeMap;
    let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for w in s.split(|c: char| !c.is_ascii_alphabetic()) {
        if !w.is_empty() {
            *m.entry(w.to_ascii_lowercase()).or_insert(0) += 1;
        }
    }
    let mut best: Option<(String, usize)> = None;
    for (w, c) in m {
        match &best {
            Some((_, bc)) if *bc >= c => {}
            _ => best = Some((w, c)),
        }
    }
    best
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("the cat, The dog"),)', f'Some(({S}("the"), 2))'), (f'({S}("b a"),)', f'Some(({S}("a"), 1))'), (f'({S}("1 2 ?"),)', "None")],
    ['top_word("the cat, The dog") == Some(("the", 2))', 'top_word("b a") == Some(("a", 1))', 'top_word("1 2 ?") == None'],
    [f'({S}(""),)', f'({S}("é"),)', f'({S}("aB Ab ab2ab"),)', f'({S}("z y z y"),)'],
    '(r.s(30, "abAB ,1"),)',
    [("Some((_, bc)) if *bc >= c => {}", "Some((_, bc)) if *bc > c => {}"),
     ("*m.entry(w.to_ascii_lowercase()).or_insert(0) += 1;", "*m.entry(w.to_string()).or_insert(0) += 1;")],
    112))

T(task(
    "cb1-dev-13-sum-fits", "Sum that must fit in i32", "sum_fits",
    "pub fn sum_fits(xs: &[i32]) -> Option<i32>",
    "Return the exact sum of `xs` if it fits in an `i32`, else `None`. Partial sums along the way may go out of "
    "range; only the final total matters. The sum of an empty slice is 0.",
    """pub fn sum_fits(xs: &[i32]) -> Option<i32> {
    let s: i64 = xs.iter().map(|&x| x as i64).sum();
    i32::try_from(s).ok()
}""",
    "(Vec<i32>,)", "{f}(&a.0)",
    [("(vec![1, 2, 3],)", "Some(6)"), ("(vec![i32::MAX, 1],)", "None"), ("(vec![i32::MAX, 1, -1],)", "Some(i32::MAX)"), ("(vec![],)", "Some(0)")],
    ["sum_fits(&[1, 2, 3]) == Some(6)", "sum_fits(&[i32::MAX, 1]) == None", "sum_fits(&[i32::MAX, 1, -1]) == Some(i32::MAX)"],
    ["(vec![i32::MIN],)", "(vec![i32::MIN, -1],)", "(vec![i32::MIN, -1, 1],)", "(vec![i32::MAX, i32::MAX, i32::MIN, i32::MIN],)"],
    "{ let n = r.usz(0, 5); ((0..n).map(|_| r.i32_any()).collect::<Vec<i32>>(),) }",
    [("let s: i64 = xs.iter().map(|&x| x as i64).sum();\n    i32::try_from(s).ok()",
      "xs.iter().try_fold(0i32, |a, &x| a.checked_add(x))")],
    113))

T(task(
    "cb1-dev-14-roman", "Integer to Roman numerals", "to_roman",
    "pub fn to_roman(n: u32) -> String",
    "Write `n` (1 to 3999) in standard Roman numerals, using the subtractive forms IV, IX, XL, XC, CD and CM.",
    """pub fn to_roman(n: u32) -> String {
    let table = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                 (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")];
    let mut n = n;
    let mut out = String::new();
    for (v, s) in table {
        while n >= v {
            out.push_str(s);
            n -= v;
        }
    }
    out
}""",
    "(u32,)", "{f}(a.0)",
    [("(1994,)", f'{S}("MCMXCIV")'), ("(4,)", f'{S}("IV")'), ("(3999,)", f'{S}("MMMCMXCIX")')],
    ['to_roman(1994) == "MCMXCIV"', 'to_roman(4) == "IV"', 'to_roman(58) == "LVIII"'],
    ["(1,)", "(3999,)", "(400,)", "(49,)", "(944,)"],
    "(r.u32r(1, 3999),)",
    [("(400, \"CD\"), ", ""), ("(9, \"IX\"), ", "")],
    114))

T(task(
    "cb1-dev-15-transpose", "Transpose a matrix", "transpose",
    "pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>",
    "`m` is rectangular: every row has the same length. Return its transpose. If `m` has no rows, or its rows "
    "are empty, return an empty vector.",
    """pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>> {
    if m.is_empty() || m[0].is_empty() {
        return Vec::new();
    }
    (0..m[0].len()).map(|j| m.iter().map(|row| row[j]).collect()).collect()
}""",
    "(Vec<Vec<i32>>,)", "{f}(&a.0)",
    [("(vec![vec![1, 2, 3], vec![4, 5, 6]],)", "vec![vec![1, 4], vec![2, 5], vec![3, 6]]"), ("(vec![],)", "Vec::<Vec<i32>>::new()"),
     ("(vec![vec![], vec![]],)", "Vec::<Vec<i32>>::new()")],
    ["transpose(&[vec![1, 2, 3], vec![4, 5, 6]]) == vec![vec![1, 4], vec![2, 5], vec![3, 6]]", "transpose(&[vec![], vec![]]) == vec![]"],
    ["(vec![],)", "(vec![vec![]],)", "(vec![vec![7]],)", "(vec![vec![1], vec![2], vec![3]],)"],
    "{ let rows = r.usz(0, 4); let cols = r.usz(0, 4); ((0..rows).map(|_| r.vec_i32(0, 0, 0).into_iter().chain((0..cols).map(|_| r.i32r(-9, 9))).collect()).collect::<Vec<Vec<i32>>>(),) }",
    [("(0..m[0].len())", "(0..m.len())"),
     ("map(|row| row[j])", "map(|row| row[row.len() - 1 - j])")],
    115))

T(task(
    "cb1-dev-16-common-prefix", "Longest common prefix", "common_prefix",
    "pub fn common_prefix(ws: &[String]) -> String",
    "Return the longest string that is a prefix of every string in `ws`, compared character by character. "
    "For an empty list return the empty string.",
    """pub fn common_prefix(ws: &[String]) -> String {
    if ws.is_empty() {
        return String::new();
    }
    let first: Vec<char> = ws[0].chars().collect();
    let mut n = first.len();
    for w in &ws[1..] {
        let k = w.chars().zip(first.iter()).take_while(|(a, b)| a == *b).count();
        if k < n {
            n = k;
        }
    }
    first[..n].iter().collect()
}""",
    "(Vec<String>,)", "{f}(&a.0)",
    [(f'(vec![{S}("flower"), {S}("flow"), {S}("flight")],)', f'{S}("fl")'), ("(vec![],)", f'{S}("")'), (f'(vec![{S}("abc")],)', f'{S}("abc")')],
    ['common_prefix(&["flower", "flow", "flight"]) == "fl"', 'common_prefix(&["abc"]) == "abc"'],
    [f'(vec![{S}("")],)', f'(vec![{S}("a"), {S}("")],)', f'(vec![{S}("éa"), {S}("éb")],)', f'(vec![{S}("ab"), {S}("abc")],)'],
    '{ let n = r.usz(0, 4); ((0..n).map(|_| r.s(5, "aab")).collect::<Vec<String>>(),) }',
    [("if k < n {", "if k > n {"), ("for w in &ws[1..] {", "for w in &ws[1..ws.len().max(2) - 1] {")],
    116))

T(task(
    "cb1-dev-17-spiral", "Spiral order of a matrix", "spiral",
    "pub fn spiral(m: &[Vec<i32>]) -> Vec<i32>",
    "`m` is rectangular. Return its elements in clockwise spiral order starting at the top-left corner: along the "
    "top row, down the right column, back along the bottom row, up the left column, then the same for the inner "
    "rectangle, and so on.",
    """pub fn spiral(m: &[Vec<i32>]) -> Vec<i32> {
    let mut out = Vec::new();
    if m.is_empty() || m[0].is_empty() {
        return out;
    }
    let (mut top, mut bottom) = (0i64, m.len() as i64 - 1);
    let (mut left, mut right) = (0i64, m[0].len() as i64 - 1);
    while top <= bottom && left <= right {
        for j in left..=right {
            out.push(m[top as usize][j as usize]);
        }
        for i in top + 1..=bottom {
            out.push(m[i as usize][right as usize]);
        }
        if top < bottom {
            for j in (left..right).rev() {
                out.push(m[bottom as usize][j as usize]);
            }
        }
        if left < right {
            for i in (top + 1..bottom).rev() {
                out.push(m[i as usize][left as usize]);
            }
        }
        top += 1;
        bottom -= 1;
        left += 1;
        right -= 1;
    }
    out
}""",
    "(Vec<Vec<i32>>,)", "{f}(&a.0)",
    [("(vec![vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]],)", "vec![1, 2, 3, 6, 9, 8, 7, 4, 5]"),
     ("(vec![vec![1, 2], vec![3, 4], vec![5, 6]],)", "vec![1, 2, 4, 6, 5, 3]"), ("(vec![vec![1, 2, 3]],)", "vec![1, 2, 3]")],
    ["spiral(&[vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]) == vec![1, 2, 3, 6, 9, 8, 7, 4, 5]",
     "spiral(&[vec![1, 2], vec![3, 4], vec![5, 6]]) == vec![1, 2, 4, 6, 5, 3]"],
    ["(vec![],)", "(vec![vec![]],)", "(vec![vec![1], vec![2], vec![3]],)", "(vec![vec![1, 2, 3, 4]],)"],
    "{ let rows = r.usz(0, 5); let cols = r.usz(1, 5); let mut k = 0; ((0..rows).map(|_| (0..cols).map(|_| { k += 1; k }).collect()).collect::<Vec<Vec<i32>>>(),) }",
    [("if top < bottom {", "if true {"), ("if left < right {", "if true {"), ("for i in top + 1..=bottom {", "for i in top + 1..bottom {")],
    117))

T(task(
    "cb1-dev-18-next-perm", "Next permutation", "next_permutation",
    "pub fn next_permutation(xs: &mut Vec<i32>) -> bool",
    "Rearrange `xs` in place into the next permutation in lexicographic order and return true. If `xs` is already "
    "the last permutation (sorted in non-increasing order), rearrange it into the first one (ascending order) and "
    "return false. Duplicates are allowed.",
    """pub fn next_permutation(xs: &mut Vec<i32>) -> bool {
    let n = xs.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && xs[i - 1] >= xs[i] {
        i -= 1;
    }
    if i == 0 {
        xs.reverse();
        return false;
    }
    let mut j = n - 1;
    while xs[j] <= xs[i - 1] {
        j -= 1;
    }
    xs.swap(i - 1, j);
    xs[i..].reverse();
    true
}""",
    "(Vec<i32>,)", "{{ let mut v = a.0.clone(); let b = {f}(&mut v); (b, v) }}",
    [("(vec![1, 2, 3],)", "(true, vec![1, 3, 2])"), ("(vec![3, 2, 1],)", "(false, vec![1, 2, 3])"), ("(vec![1, 1, 5],)", "(true, vec![1, 5, 1])")],
    ["[1, 2, 3] becomes [1, 3, 2] and returns true", "[3, 2, 1] becomes [1, 2, 3] and returns false", "[1, 1, 5] becomes [1, 5, 1]"],
    ["(vec![],)", "(vec![4],)", "(vec![2, 2, 2],)", "(vec![1, 3, 2],)"],
    "(r.vec_i32(6, 0, 3),)",
    [("while i > 0 && xs[i - 1] >= xs[i] {", "while i > 0 && xs[i - 1] > xs[i] {"), ("while xs[j] <= xs[i - 1] {", "while xs[j] < xs[i - 1] {"),
     ("    xs[i..].reverse();\n    true", "    xs[i..].sort();\n    xs[i..].reverse();\n    true")],
    118))

T(task(
    "cb1-dev-19-hamming", "Hamming distance of byte strings", "hamming",
    "pub fn hamming(a: &[u8], b: &[u8]) -> Option<u32>",
    "Return the number of bit positions in which `a` and `b` differ, or `None` if they have different lengths.",
    """pub fn hamming(a: &[u8], b: &[u8]) -> Option<u32> {
    if a.len() != b.len() {
        return None;
    }
    Some(a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum())
}""",
    "(Vec<u8>, Vec<u8>)", "{f}(&a.0, &a.1)",
    [("(vec![0xff], vec![0x0f])", "Some(4)"), ("(vec![], vec![])", "Some(0)"), ("(vec![1], vec![1, 2])", "None")],
    ["hamming(&[0xff], &[0x0f]) == Some(4)", "hamming(&[], &[]) == Some(0)", "hamming(&[1], &[1, 2]) == None"],
    ["(vec![0; 3], vec![255; 3])", "(vec![], vec![0])", "(vec![170, 85], vec![85, 170])"],
    "{ let n = r.usz(0, 6); let m = if r.below(5) == 0 { r.usz(0, 6) } else { n }; ((0..n).map(|_| r.next() as u8).collect::<Vec<u8>>(), (0..m).map(|_| r.next() as u8).collect::<Vec<u8>>()) }",
    [("if a.len() != b.len() {\n        return None;\n    }", ""), ("(x ^ y).count_ones()", "((x ^ y) != 0) as u32")],
    119))

T(task(
    "cb1-dev-20-ipv4", "Strict IPv4 parser", "parse_ipv4",
    "pub fn parse_ipv4(s: &str) -> Option<u32>",
    "Parse a dotted-quad IPv4 address like `192.168.0.1` into a `u32` (first part in the highest byte). Accept "
    "exactly four parts separated by single dots. Each part is 1 to 3 ASCII digits with a value of at most 255 and "
    "no leading zero unless the part is exactly `0`. Anything else, including spaces or signs, gives `None`.",
    """pub fn parse_ipv4(s: &str) -> Option<u32> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut out = 0u32;
    for p in parts {
        if p.is_empty() || p.len() > 3 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if p.len() > 1 && p.starts_with('0') {
            return None;
        }
        let v: u32 = p.parse().ok()?;
        if v > 255 {
            return None;
        }
        out = (out << 8) | v;
    }
    Some(out)
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("192.168.0.1"),)', "Some(0xC0A80001)"), (f'({S}("01.2.3.4"),)', "None"), (f'({S}("1.2.3"),)', "None"), (f'({S}("0.0.0.0"),)', "Some(0)")],
    ['parse_ipv4("192.168.0.1") == Some(0xC0A80001)', 'parse_ipv4("01.2.3.4") == None', 'parse_ipv4("1.2.3") == None'],
    [f'({S}("255.255.255.255"),)', f'({S}("256.1.1.1"),)', f'({S}("1..2.3"),)', f'({S}("1.2.3.4."),)', f'({S}("+1.2.3.4"),)', f'({S}(" 1.2.3.4"),)', f'({S}("1.2.3.0004"),)', f'({S}(""),)'],
    '{ let n = r.usz(1, 5); let mut parts = Vec::new(); for _ in 0..n { parts.push(match r.below(5) { 0 => r.s(3, "0123456789+ "), 1 => format!("0{}", r.below(10)), _ => r.below(300).to_string() }); } (parts.join("."),) }',
    [("if p.len() > 1 && p.starts_with('0') {\n            return None;\n        }", ""), ("if v > 255 {", "if v > 256 {"),
     ("if p.is_empty() || p.len() > 3 || !p.bytes().all(|b| b.is_ascii_digit()) {", "if p.is_empty() || p.len() > 3 {")],
    120))

T(task(
    "cb1-dev-21-base64", "Base64 encode", "base64",
    "pub fn base64(data: &[u8]) -> String",
    "Encode `data` in standard Base64 (alphabet `A-Z a-z 0-9 + /`) with `=` padding so the output length is a "
    "multiple of 4. No line breaks.",
    """pub fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for ch in data.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(A[(n >> 18) as usize & 63] as char);
        out.push(A[(n >> 12) as usize & 63] as char);
        out.push(if ch.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if ch.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    out
}""",
    "(Vec<u8>,)", "{f}(&a.0)",
    [("(b\"Man\".to_vec(),)", f'{S}("TWFu")'), ("(b\"Ma\".to_vec(),)", f'{S}("TWE=")'), ("(b\"M\".to_vec(),)", f'{S}("TQ==")'), ("(vec![],)", f'{S}("")')],
    ['base64(b"Man") == "TWFu"', 'base64(b"Ma") == "TWE="', 'base64(b"M") == "TQ=="'],
    ["(vec![],)", "(vec![0xff, 0xff, 0xff],)", "(vec![0xfb, 0xff],)", "(vec![0],)"],
    "(r.bytes(10),)",
    [("const A: &[u8; 64] = b\"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/\";",
      "const A: &[u8; 64] = b\"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_\";"),
     ("out.push(if ch.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });", "out.push(A[(n >> 6) as usize & 63] as char);")],
    121))

T(task(
    "cb1-dev-22-adler32", "Adler-32 checksum", "adler32",
    "pub fn adler32(data: &[u8]) -> u32",
    "Compute the Adler-32 checksum of `data`: A starts at 1 and B at 0; for each byte, A = (A + byte) mod 65521 "
    "and then B = (B + A) mod 65521. The result is B * 65536 + A.",
    """pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}""",
    "(Vec<u8>,)", "{f}(&a.0)",
    [("(b\"Wikipedia\".to_vec(),)", "0x11E60398"), ("(vec![],)", "1")],
    ['adler32(b"Wikipedia") == 0x11E60398', "adler32(&[]) == 1"],
    ["(vec![255; 5000],)", "(vec![0],)", "(vec![255],)"],
    "{ let n = r.usz(0, 6000); ((0..n).map(|_| r.next() as u8).collect::<Vec<u8>>(),) }",
    [("a = (a + x as u32) % 65521;", "a = (a + x as u32) % 65536;"), ("(b << 16) | a", "(a << 16) | b")],
    122, sweep=300))

T(task(
    "cb1-dev-23-snake", "camelCase to snake_case", "to_snake",
    "pub fn to_snake(s: &str) -> String",
    "Convert `s` to snake_case: insert `_` before every ASCII uppercase letter that is not the first character, "
    "and lowercase every ASCII uppercase letter. Leave all other characters as they are.",
    """pub fn to_snake(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("parseHttpURL"),)', f'{S}("parse_http_u_r_l")'), (f'({S}("Abc"),)', f'{S}("abc")'), (f'({S}("x_y"),)', f'{S}("x_y")')],
    ['to_snake("parseHttpURL") == "parse_http_u_r_l"', 'to_snake("Abc") == "abc"'],
    [f'({S}(""),)', f'({S}("A"),)', f'({S}("éA"),)', f'({S}("AB"),)'],
    '(r.s(10, "aBzZ_é"),)',
    [("if i > 0 {", "if i > 1 {"), ("out.push(c.to_ascii_lowercase());", "out.push(c);")],
    123))

T(task(
    "cb1-dev-24-max-subarray", "Maximum subarray sum", "max_subarray",
    "pub fn max_subarray(xs: &[i32]) -> Option<i64>",
    "Return the largest sum of a non-empty contiguous run of `xs`, or `None` if `xs` is empty. Sums can exceed "
    "the `i32` range.",
    """pub fn max_subarray(xs: &[i32]) -> Option<i64> {
    let mut best: Option<i64> = None;
    let mut cur: i64 = 0;
    for &x in xs {
        let x = x as i64;
        cur = if cur > 0 { cur + x } else { x };
        best = Some(match best { Some(b) if b >= cur => b, _ => cur });
    }
    best
}""",
    "(Vec<i32>,)", "{f}(&a.0)",
    [("(vec![-2, 1, -3, 4, -1, 2, 1, -5, 4],)", "Some(6)"), ("(vec![-3, -1, -2],)", "Some(-1)"), ("(vec![],)", "None")],
    ["max_subarray(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]) == Some(6)", "max_subarray(&[-3, -1, -2]) == Some(-1)"],
    ["(vec![i32::MAX, i32::MAX],)", "(vec![i32::MIN],)", "(vec![0],)", "(vec![i32::MIN, i32::MIN],)"],
    "{ let n = r.usz(0, 10); ((0..n).map(|_| if r.below(6) == 0 { r.i32_any() } else { r.i32r(-9, 9) }).collect::<Vec<i32>>(),) }",
    [("cur = if cur > 0 { cur + x } else { x };", "cur = if cur + x > 0 { cur + x } else { 0 };"),
     ("best = Some(match best { Some(b) if b >= cur => b, _ => cur });", "best = Some(match best { Some(b) if b >= cur => b, _ => cur.max(0) });")],
    124))

T(task(
    "cb1-dev-25-dedup-first", "Remove duplicates, keep first", "dedup_first",
    "pub fn dedup_first(xs: &[i32]) -> Vec<i32>",
    "Return the values of `xs` with every repeat removed, keeping the first occurrence of each value and the "
    "original order.",
    """pub fn dedup_first(xs: &[i32]) -> Vec<i32> {
    let mut seen = std::collections::HashSet::new();
    xs.iter().copied().filter(|x| seen.insert(*x)).collect()
}""",
    "(Vec<i32>,)", "{f}(&a.0)",
    [("(vec![3, 1, 3, 2, 1],)", "vec![3, 1, 2]"), ("(vec![],)", "Vec::<i32>::new()")],
    ["dedup_first(&[3, 1, 3, 2, 1]) == vec![3, 1, 2]"],
    ["(vec![],)", "(vec![5, 5, 5],)", "(vec![i32::MIN, i32::MAX, i32::MIN],)"],
    "(r.vec_i32(12, -4, 4),)",
    [("filter(|x| seen.insert(*x))", "filter(|x| { seen.insert(*x); true })")],
    125))

T(task(
    "cb1-dev-26-palindrome", "Alphanumeric palindrome", "is_pal",
    "pub fn is_pal(s: &str) -> bool",
    "Return true if `s` reads the same forwards and backwards after removing every character that is not an "
    "ASCII letter or digit and ignoring ASCII case. A string with nothing left is a palindrome.",
    """pub fn is_pal(s: &str) -> bool {
    let v: Vec<u8> = s.bytes().filter(|b| b.is_ascii_alphanumeric()).map(|b| b.to_ascii_lowercase()).collect();
    v.iter().eq(v.iter().rev())
}""",
    "(String,)", "{f}(&a.0)",
    [(f'({S}("A man, a plan, a canal: Panama"),)', "true"), (f'({S}("ab"),)', "false"), (f'({S}(",."),)', "true")],
    ['is_pal("A man, a plan, a canal: Panama") == true', 'is_pal("ab") == false', 'is_pal(",.") == true'],
    [f'({S}(""),)', f'({S}("é a é"),)', f'({S}("0P"),)', f'({S}("Aa"),)'],
    '(r.s(9, "abAB1 ,"),)',
    [(".map(|b| b.to_ascii_lowercase())", ""), ("filter(|b| b.is_ascii_alphanumeric())", "filter(|b| b.is_ascii_alphabetic())")],
    126))

T(task(
    "cb1-dev-27-collatz", "Collatz steps", "collatz_steps",
    "pub fn collatz_steps(n: u64) -> Option<u32>",
    "Count the steps the Collatz map takes to reach 1 from `n`: an even number is halved, an odd number becomes "
    "3n + 1. Starting at 1 takes 0 steps. Return `None` for `n == 0`, or if any step would overflow a `u64`.",
    """pub fn collatz_steps(n: u64) -> Option<u32> {
    if n == 0 {
        return None;
    }
    let mut n = n;
    let mut steps = 0u32;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { n.checked_mul(3)?.checked_add(1)? };
        steps += 1;
    }
    Some(steps)
}""",
    "(u64,)", "{f}(a.0)",
    [("(1,)", "Some(0)"), ("(6,)", "Some(8)"), ("(0,)", "None"), ("(u64::MAX,)", "None")],
    ["collatz_steps(1) == Some(0)", "collatz_steps(6) == Some(8)", "collatz_steps(0) == None"],
    ["(2,)", "(27,)", "(u64::MAX - 1,)", "(u64::MAX / 3,)", "(1 << 63,)"],
    "(match r.below(4) { 0 => r.u64_any(), _ => r.below(1_000_000_000_000) },)",
    [("n.checked_mul(3)?.checked_add(1)?", "n.wrapping_mul(3).wrapping_add(1)"), ("if n == 0 {\n        return None;\n    }", "if n == 0 {\n        return Some(0);\n    }")],
    127, sweep=1500))

T(task(
    "cb1-dev-28-pascal", "Row of Pascal's triangle", "pascal_row",
    "pub fn pascal_row(n: u32) -> Vec<u64>",
    "Return row `n` of Pascal's triangle (row 0 is `[1]`, row 3 is `[1, 3, 3, 1]`), for `n` from 0 to 60.",
    """pub fn pascal_row(n: u32) -> Vec<u64> {
    let mut row = vec![1u64];
    for k in 0..n as u64 {
        let prev = *row.last().unwrap();
        row.push((prev as u128 * (n as u64 - k) as u128 / (k + 1) as u128) as u64);
    }
    row
}""",
    "(u32,)", "{f}(a.0)",
    [("(0,)", "vec![1]"), ("(3,)", "vec![1, 3, 3, 1]"), ("(5,)", "vec![1, 5, 10, 10, 5, 1]")],
    ["pascal_row(0) == vec![1]", "pascal_row(3) == vec![1, 3, 3, 1]"],
    ["(60,)", "(1,)", "(59,)"],
    "(r.u32r(0, 60),)",
    [("for k in 0..n as u64 {", "for k in 0..(n as u64).saturating_sub(1) {"), ("row.push((prev as u128 * (n as u64 - k) as u128 / (k + 1) as u128) as u64);", "row.push(((prev as f64) * ((n as u64 - k) as f64) / ((k + 1) as f64)).round() as u64);")],
    128, sweep=200))

T(task(
    "cb1-dev-29-days-in-month", "Days in a month", "days_in_month",
    "pub fn days_in_month(year: i32, month: u32) -> Option<u32>",
    "Return the number of days in `month` (1 to 12) of `year` in the proleptic Gregorian calendar, or `None` for "
    "a month outside 1 to 12. Leap years are divisible by 4, except century years not divisible by 400. Years "
    "may be zero or negative.",
    """pub fn days_in_month(year: i32, month: u32) -> Option<u32> {
    let leap = year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0);
    Some(match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if leap { 29 } else { 28 },
        _ => return None,
    })
}""",
    "(i32, u32)", "{f}(a.0, a.1)",
    [("(2024, 2)", "Some(29)"), ("(1900, 2)", "Some(28)"), ("(2000, 2)", "Some(29)"), ("(2023, 13)", "None"), ("(-4, 2)", "Some(29)")],
    ["days_in_month(2024, 2) == Some(29)", "days_in_month(1900, 2) == Some(28)", "days_in_month(2023, 13) == None"],
    ["(0, 2)", "(-100, 2)", "(-400, 2)", "(2023, 0)", "(i32::MIN, 2)", "(i32::MAX, 12)"],
    "(r.i32r(-2500, 2500), r.u32r(0, 14))",
    [("(year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)", "(year.rem_euclid(100) != 0)"),
     ("4 | 6 | 9 | 11 => 30,", "4 | 6 | 9 => 30,\n        11 => 31,"), ("let leap = year.rem_euclid(4) == 0", "let leap = year % 4 == 0 && year > 0")],
    129))

T(task(
    "cb1-dev-30-reverse-bits", "Reverse the low n bits", "reverse_low_bits",
    "pub fn reverse_low_bits(x: u32, n: u32) -> u32",
    "Reverse the order of the lowest `n` bits of `x` (0 to 32) and return them; every higher bit of the result is "
    "0. For `n == 0` return 0.",
    """pub fn reverse_low_bits(x: u32, n: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..n {
        if (x >> i) & 1 == 1 {
            out |= 1 << (n - 1 - i);
        }
    }
    out
}""",
    "(u32, u32)", "{f}(a.0, a.1)",
    [("(0b1101, 4)", "0b1011"), ("(0b1101, 3)", "0b101"), ("(u32::MAX, 0)", "0"), ("(1, 32)", "1 << 31")],
    ["reverse_low_bits(0b1101, 4) == 0b1011", "reverse_low_bits(0b1101, 3) == 0b101", "reverse_low_bits(1, 32) == 1 << 31"],
    ["(u32::MAX, 32)", "(u32::MAX, 31)", "(0x8000_0000, 32)", "(0, 5)", "(0xffff_fff0, 4)"],
    "(r.u32_any(), r.u32r(0, 32))",
    [("for i in 0..n {", "for i in 0..n.min(31) {"), ("out |= 1 << (n - 1 - i);", "out |= 1 << (31 - i);")],
    130))

T(task(
    "cb1-dev-31-ranges", "Compress sorted integers into ranges", "ranges",
    "pub fn ranges(xs: &[i32]) -> String",
    "`xs` is strictly increasing. Describe it as comma-separated ranges: a run of consecutive integers of length "
    "2 or more becomes `a-b`, a lone value is written alone. No spaces. Empty input gives an empty string. "
    "Negative numbers keep their sign, so `-3--1` is the run from -3 to -1.",
    """pub fn ranges(xs: &[i32]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        let mut j = i;
        while j + 1 < xs.len() && xs[j] as i64 + 1 == xs[j + 1] as i64 {
            j += 1;
        }
        if j > i {
            parts.push(format!("{}-{}", xs[i], xs[j]));
        } else {
            parts.push(xs[i].to_string());
        }
        i = j + 1;
    }
    parts.join(",")
}""",
    "(Vec<i32>,)", "{f}(&a.0)",
    [("(vec![1, 2, 3, 5, 7, 8],)", f'{S}("1-3,5,7-8")'), ("(vec![-3, -2, -1, 4],)", f'{S}("-3--1,4")'), ("(vec![],)", f'{S}("")')],
    ['ranges(&[1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"', 'ranges(&[-3, -2, -1, 4]) == "-3--1,4"'],
    ["(vec![],)", "(vec![i32::MAX - 1, i32::MAX],)", "(vec![i32::MIN, i32::MAX],)", "(vec![0],)"],
    "{ let mut v = r.vec_i32(10, -6, 6); v.sort(); v.dedup(); (v,) }",
    [("if j > i {", "if j > i + 1 {"), ("parts.join(\",\")", "parts.join(\", \")")],
    131))

T(task(
    "cb1-dev-32-window-max", "Sliding window maximum", "window_max",
    "pub fn window_max(xs: &[i32], k: usize) -> Vec<i32>",
    "Return the maximum of every window of `k` consecutive elements of `xs`, from left to right. If `k` is 0 or "
    "larger than the length, return an empty vector.",
    """pub fn window_max(xs: &[i32], k: usize) -> Vec<i32> {
    if k == 0 || k > xs.len() {
        return Vec::new();
    }
    xs.windows(k).map(|w| *w.iter().max().unwrap()).collect()
}""",
    "(Vec<i32>, usize)", "{f}(&a.0, a.1)",
    [("(vec![1, 3, -1, -3, 5, 3, 6, 7], 3)", "vec![3, 3, 5, 5, 6, 7]"), ("(vec![1, 2], 3)", "Vec::<i32>::new()"), ("(vec![4, 2], 1)", "vec![4, 2]")],
    ["window_max(&[1, 3, -1, -3, 5, 3, 6, 7], 3) == vec![3, 3, 5, 5, 6, 7]", "window_max(&[1, 2], 3) == vec![]"],
    ["(vec![], 0)", "(vec![], 1)", "(vec![5], 1)", "(vec![1, 2, 3], 0)", "(vec![i32::MIN, i32::MIN], 2)"],
    "(r.vec_i32(10, -9, 9), r.usz(0, 11))",
    [("if k == 0 || k > xs.len() {", "if k > xs.len() {"),
     ("map(|w| *w.iter().max().unwrap())", "map(|w| *w.iter().min().unwrap())")],
    132))
