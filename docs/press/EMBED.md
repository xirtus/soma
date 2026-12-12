# Embedding Soma Press on xirtus.com and andreas.me

Both sites are static (Astro builds on shared hosting), so the press feed is
scraped in the browser at page load. Paste this where the latest reports
should appear — no rebuild is needed when a new post lands in
`docs/press/`, only this one-time snippet.

## xirtus.com (full technical reports)

```html
<div id="soma-press" data-site="xirtus.com" data-limit="5"></div>
<script src="https://xirtus.github.io/soma/embed.js" defer></script>
```

## andreas.me (personal announcements)

```html
<div id="soma-press" data-site="andreas.me" data-limit="3"></div>
<script src="https://xirtus.github.io/soma/embed.js" defer></script>
```

The script fetches `https://xirtus.github.io/soma/feed.json`, filters posts
by the `audiences` frontmatter field, and renders title, date, and summary
as `.soma-press-item` articles linking to the full report. Style
`.soma-press-item`, `.soma-press-date` in the site CSS to match each site.

## Other consumers

- Feed: <https://xirtus.github.io/soma/feed.json>
- RSS: <https://xirtus.github.io/soma/rss.xml>
- Index: <https://xirtus.github.io/soma/>
- Source of truth: `docs/press/*.md` in <https://github.com/xirtus/soma>

Anything that can fetch JSON can scrape the feed — a cron job on the hosting
account, an Astro build step, or a metaspace board.
