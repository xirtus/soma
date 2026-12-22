#!/usr/bin/env python3
"""Build the Soma press site from docs/press/*.md.

Stdlib only, no dependencies. Run from the repo root:

    python3 tools/press/build_press.py [--out dist-press]

Outputs: index.html, <slug>/index.html per post, feed.json, rss.xml, embed.js.
feed.json is what xirtus.com / andreas.me scrape (see docs/press/EMBED.md).
Posts are Markdown with simple `key: value` frontmatter between --- lines.
Files named README.md, TEMPLATE.md and EMBED.md are not posts.
"""
import argparse
import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parents[2]
PRESS_DIR = ROOT / "docs" / "press"
SKIP = {"README.md", "TEMPLATE.md", "EMBED.md"}
BASE_URL = "https://xirtus.github.io/soma"


def parse_post(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    meta, body = {}, text
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            for line in text[4:end].splitlines():
                if ":" in line and not line.startswith((" ", "-")):
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"').strip("'")
            body = text[end + 5:]
    slug = meta.get("slug") or re.sub(r"^\d{4}-\d{2}-\d{2}-", "", path.stem)
    title = meta.get("title") or slug.replace("-", " ").title()
    audiences = [a.strip() for a in meta.get("audiences", "xirtus.com,andreas.me").split(",") if a.strip()]
    tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
    return {
        "slug": slug,
        "title": title,
        "date": meta.get("date", ""),
        "summary": meta.get("summary", ""),
        "audiences": audiences,
        "tags": tags,
        "status": meta.get("status", "published"),
        "source": meta.get("source", ""),
        "url": f"{BASE_URL}/{slug}/",
        "github_url": f"https://github.com/xirtus/soma/blob/main/docs/press/{path.name}",
        "body_md": body.strip(),
    }


def inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', s)
    return s


def md_to_html(md: str) -> str:
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            buf = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
        elif re.match(r"^\|.*\|\s*$", line) and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|\s*$", lines[i + 1]):
            head = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and re.match(r"^\|.*\|\s*$", lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            th = "".join(f"<th>{inline(c)}</th>" for c in head)
            trs = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")
        elif re.match(r"^#{1,6}\s", line):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>"); i += 1
        elif re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i])); i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
        elif re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i])); i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ol>")
        elif line.startswith("> "):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip("> ").rstrip()); i += 1
            out.append(f"<blockquote>{inline(' '.join(buf))}</blockquote>")
        elif line.strip() in ("---", "***"):
            out.append("<hr>"); i += 1
        elif not line.strip():
            i += 1
        else:
            buf = [line.strip()]; i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,6}\s|\s*[-*]\s+|\s*\d+\.\s+|> |\||```)", lines[i]):
                buf.append(lines[i].strip()); i += 1
            out.append(f"<p>{inline(' '.join(buf))}</p>")
    return "\n".join(out)


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Soma Press</title>
<meta name="description" content="{summary}">
<style>
body{{font-family:Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;line-height:1.65;color:#1a1a2e;background:#fafaf7}}
@media(prefers-color-scheme:dark){{body{{color:#e8e8f0;background:#12121c}}a{{color:#7dd3fc}}}}
code{{font-size:.9em}}pre{{overflow-x:auto;padding:1rem;background:rgba(127,127,127,.15)}}
table{{border-collapse:collapse;display:block;overflow-x:auto}}th,td{{border:1px solid rgba(127,127,127,.4);padding:.4rem .6rem;text-align:left}}
.meta{{opacity:.75;font-size:.9rem}}blockquote{{border-left:3px solid #888;margin-left:0;padding-left:1rem;opacity:.9}}
</style></head><body>
<p class="meta"><a href="../">Soma Press</a> · <a href="https://github.com/xirtus/soma">github.com/xirtus/soma</a> · <a href="https://xirtus.com">xirtus.com</a> · <a href="https://andreas.me">andreas.me</a></p>
{body}
</body></html>
"""

EMBED_JS = """// Soma press embed: <div id="soma-press" data-site="xirtus.com" data-limit="5"></div>
// <script src="https://xirtus.github.io/soma/embed.js" defer></script>
(function () {
  var el = document.getElementById("soma-press");
  if (!el) return;
  var site = el.getAttribute("data-site") || "";
  var limit = parseInt(el.getAttribute("data-limit") || "5", 10);
  fetch("https://xirtus.github.io/soma/feed.json")
    .then(function (r) { return r.json(); })
    .then(function (feed) {
      var posts = feed.posts.filter(function (p) {
        return !site || p.audiences.indexOf(site) !== -1;
      }).slice(0, limit);
      el.innerHTML = posts.map(function (p) {
        return '<article class="soma-press-item"><h3><a href="' + p.url + '">' +
          p.title + '</a></h3><p class="soma-press-date">' + p.date + '</p><p>' +
          p.summary + '</p></article>';
      }).join("");
    })
    .catch(function () { el.innerHTML = ""; });
})();
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist-press"))
    ap.add_argument("--write-index", action="store_true", help="regenerate docs/press/index.json from post frontmatter")
    args = ap.parse_args()
    out = Path(args.out)
    posts = [parse_post(p) for p in sorted(PRESS_DIR.glob("*.md")) if p.name not in SKIP]
    posts = [p for p in posts if p["status"] != "draft"]
    posts.sort(key=lambda p: p["date"], reverse=True)
    if not posts:
        print("no press posts found", file=sys.stderr); return 1
    out.mkdir(parents=True, exist_ok=True)
    for p in posts:
        p["body_html"] = md_to_html(p["body_md"])
        d = out / p["slug"]; d.mkdir(exist_ok=True)
        body = f"<h1>{html.escape(p['title'])}</h1>\n<p class=\"meta\">{html.escape(p['date'])}</p>\n" + p["body_html"]
        (d / "index.html").write_text(
            PAGE.format(title=html.escape(p["title"]), summary=html.escape(p["summary"]), body=body),
            encoding="utf-8")
    items = "\n".join(
        f'<article><h2><a href="{p["slug"]}/">{html.escape(p["title"])}</a></h2>'
        f'<p class="meta">{html.escape(p["date"])}</p><p>{html.escape(p["summary"])}</p></article>'
        for p in posts)
    (out / "index.html").write_text(
        PAGE.format(title="Soma Press", summary="Soma press reports, sprint notes and discoveries.",
                    body="<h1>Soma Press</h1>\n" + items), encoding="utf-8")
    if args.write_index:
        index = {"posts": [{**{k: p[k] for k in ("slug", "title", "date", "summary", "audiences", "tags")},
                            "url": p["github_url"]} for p in posts]}
        (PRESS_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {PRESS_DIR / 'index.json'}")
    feed = {"generated_at": datetime.now(timezone.utc).isoformat(), "posts": [
        {k: p[k] for k in ("slug", "title", "date", "summary", "audiences", "tags", "url", "github_url")}
        for p in posts]}
    (out / "feed.json").write_text(json.dumps(feed, indent=2), encoding="utf-8")
    rss_items = "\n".join(
        f"<item><title>{xml_escape(p['title'])}</title><link>{p['url']}</link>"
        f"<guid>{p['url']}</guid><pubDate>{xml_escape(p['date'])}</pubDate>"
        f"<description>{xml_escape(p['summary'])}</description></item>" for p in posts)
    (out / "rss.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel>'
        "<title>Soma Press</title><link>" + BASE_URL + "/</link>"
        "<description>Soma press reports, sprint notes and discoveries.</description>"
        + rss_items + "</channel></rss>\n", encoding="utf-8")
    (out / "embed.js").write_text(EMBED_JS, encoding="utf-8")
    print(f"built {len(posts)} press post(s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
