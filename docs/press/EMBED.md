# Embedding Soma Press on xirtus.com and andreas.me

Both sites are static (Astro builds on shared hosting), so the press feed is
scraped in the browser at page load, straight from this folder in GitHub.
Paste this where the latest reports should appear — no rebuild is needed when
a new post lands in `docs/press/`, only this one-time snippet. A post pushed
to `main` appears on the sites immediately.

## xirtus.com (full technical reports)

```html
<div id="soma-press" data-site="xirtus.com" data-limit="5"></div>
<script src="https://cdn.jsdelivr.net/gh/xirtus/soma@main/docs/press/embed.js" defer></script>
```

## andreas.me (personal announcements)

```html
<div id="soma-press" data-site="andreas.me" data-limit="3"></div>
<script src="https://cdn.jsdelivr.net/gh/xirtus/soma@main/docs/press/embed.js" defer></script>
```

`embed.js` lists `docs/press/` via the GitHub API, reads each post's
frontmatter from the raw Markdown, filters by the `audiences` field, and
renders title, date, and summary as `.soma-press-item` articles linking to
the full report on GitHub. Style `.soma-press-item` and `.soma-press-date`
in each site's CSS.

## Optional upgrade: GitHub Pages edition

`tools/press/build_press.py` builds a standalone press site (index, per-post
pages, `feed.json`, `rss.xml`). To auto-deploy it to
`https://xirtus.github.io/soma/` on every press push, add
`.github/workflows/press.yml` (contents in the pipeline zip / ask an agent
with workflow permission) and set Settings → Pages → Source: GitHub Actions.
The browser scrape above works with or without it.
