# SPDX-License-Identifier: Apache-2.0
"""Turn a model reply into {path: new_content}. Deterministic, no model in the loop.

Two accepted forms, described to the model in the prompt:

1. Whole file:      ```rust path=src/lib.rs
                    <entire new file>
                    ```
2. Search/replace:  src/lib.rs
                    <<<<<<< SEARCH
                    <exact lines from the file>
                    =======
                    <replacement>
                    >>>>>>> REPLACE
"""
import re


class PatchError(Exception):
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind  # no_patch | bad_path | apply_failed


_THINK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S)
_SR = re.compile(r"^<{5,9} SEARCH[^\n]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} REPLACE[^\n]*$", re.S | re.M)
_FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.S | re.M)
_PATHISH = re.compile(r"[\w./-]+\.\w+")


def _norm_path(p):
    p = p.strip().strip("`*:# ").strip()
    return p[2:] if p.startswith("./") else p


def _tokens_in(line):
    return [_norm_path(m.group(0)) for m in _PATHISH.finditer(line)]


def _path_before(text, idx, editable, start=0):
    """Nearest preceding non-blank, non-fence line that names a file (editable preferred)."""
    lines = text[start:idx].splitlines()
    for line in reversed(lines[-8:]):
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        if s.startswith("<<<<<<<") or s.startswith("=======") or s.startswith(">>>>>>>"):
            continue
        toks = _tokens_in(s)
        if toks:
            for t in toks:
                if t in editable:
                    return t
            return toks[0]
        cand = _norm_path(s)
        if _PATHISH.fullmatch(cand):
            return cand
        break
    return None


def _rstrip_lines_map(s):
    """Return (content with trailing spaces/tabs stripped per line, map from new index to old)."""
    out, idx = [], []
    i, n = 0, len(s)
    while i < n:
        j = s.find("\n", i)
        end = n if j < 0 else j
        k = end
        while k > i and s[k - 1] in " \t":
            k -= 1
        out.append(s[i:k])
        idx.extend(range(i, k))
        if j >= 0:
            out.append("\n")
            idx.append(j)
            i = j + 1
        else:
            break
    return "".join(out), idx


def _replace_once(content, search, repl, path):
    if search == "":
        raise PatchError("apply_failed", f"{path}: empty SEARCH block")
    n = content.count(search)
    if n == 1:
        return content.replace(search, repl, 1)
    if n > 1:
        raise PatchError("apply_failed", f"{path}: SEARCH block matches {n} places")
    # Tolerate trailing-whitespace differences without changing unrelated lines or repl.
    c_norm, cmap = _rstrip_lines_map(content)
    s_norm, _ = _rstrip_lines_map(search)
    if s_norm and c_norm.count(s_norm) == 1:
        pos = c_norm.index(s_norm)
        start = cmap[pos]
        end = cmap[pos + len(s_norm) - 1] + 1
        return content[:start] + repl + content[end:]
    raise PatchError("apply_failed", f"{path}: SEARCH block not found")


def parse_reply(reply, files):
    """files: {editable_path: current_content}. Returns {path: new_content} for changed files."""
    if not reply or not reply.strip():
        raise PatchError("no_patch", "empty reply")
    text = _THINK.sub("", reply).replace("\r\n", "\n")
    editable = set(files)
    out = dict(files)
    touched = set()

    srs = list(_SR.finditer(text))
    if srs:
        active = None
        prev_end = 0
        for m in srs:
            path = _path_before(text, m.start(), editable, prev_end)
            if path is None:
                path = active
            if path is None:
                path = _path_before(text, m.start(), editable, 0)
            if path is None and len(editable) == 1:
                path = next(iter(editable))
            if path is None:
                raise PatchError("no_patch", "search/replace block without a file path")
            if path not in editable:
                raise PatchError("bad_path", f"{path} is not editable")
            out[path] = _replace_once(out[path], m.group(1), m.group(2), path)
            touched.add(path)
            active = path
            prev_end = m.end()
        return {p: out[p] for p in touched}

    blocks = []
    for m in _FENCE.finditer(text):
        info, body = m.group(1).strip(), m.group(2)
        path = None
        pm = re.search(r"path\s*=\s*[\"']?([^\s\"']+)", info)
        if pm:
            path = _norm_path(pm.group(1))
        else:
            toks = _tokens_in(info)
            if toks:
                path = next((t for t in toks if t in editable), toks[0])
            if path is None:
                first = body.split("\n", 1)[0]
                fm = re.match(r"\s*//\s*(?:path|file)\s*[:=]\s*(\S+)\s*$", first)
                if fm:
                    path, body = _norm_path(fm.group(1)), body.split("\n", 1)[1] if "\n" in body else ""
            if path is None:
                path = _path_before(text, m.start(), editable)
        blocks.append((path, info, body))

    named = [(p, b) for p, _, b in blocks if p]
    if named:
        for p, b in named:
            if p not in editable:
                raise PatchError("bad_path", f"{p} is not editable")
            out[p] = b
            touched.add(p)
        return {p: out[p] for p in touched}
    if len(editable) == 1:
        code = [b for _, info, b in blocks if info.split(" ")[0].lower() in ("rust", "rs", "")]
        if code:
            p = next(iter(editable))
            return {p: max(code, key=len)}
    raise PatchError("no_patch", "no file block or search/replace block found")
