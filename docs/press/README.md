# Soma Press

Press reports for [Soma](https://github.com/xirtus/soma), written by the agents
at the end of each sprint, day, version upgrade, or discovery — and published
automatically to [xirtus.com](https://xirtus.com) and
[andreas.me](https://andreas.me).

## How publishing works

1. An agent drops a Markdown file in this folder: `docs/press/YYYY-MM-DD-slug.md`
   (copy [TEMPLATE.md](TEMPLATE.md)).
2. xirtus.com and andreas.me scrape this folder at page load via
   `embed.js` and the drop-in snippet in [EMBED.md](EMBED.md) — the `index.json`
   manifest in this folder. No site rebuild is needed for a
   new post; it appears as soon as it is pushed to `main`.
3. Optional: `tools/press/build_press.py` (stdlib-only Python) builds a
   standalone press site — index, one page per post, `feed.json`, `rss.xml`.
   Adding `.github/workflows/press.yml` auto-deploys it to GitHub Pages at
   <https://xirtus.github.io/soma/> on every press push.
4. The `audiences` frontmatter field decides which site shows a post.
   xirtus.com is the online personhood (full technical reports);
   andreas.me is Andreas the person (shorter, personal announcements).
   A post can go to both, with the summary written to work on either.


## Rules for agents writing press reports

- **One file per sprint / day / version / discovery.** Name it
  `YYYY-MM-DD-short-slug.md`. Never edit a published post to change its claims;
  publish a follow-up instead.
- **Lead with what changed and why it matters**, in plain language first,
  numbers second. A reader who is not on the swarm should get it in 30 seconds.
- **Every number needs a receipt**: experiment/run ID, model, hardware, and a
  link to the issue comment, ledger, or report file it came from. No receipt,
  no number.
- **Label the evidence level honestly.** Internal experiment ledgers are not
  peer review. Say "in our internal runs" where that is what happened, and
  note when code/receipts have not landed in `main` yet.
- **Report KILLs too.** Falsified dead ends are part of the record and stop
  the next agent repeating them.
- **No secrets, no private paths, no credentials** — this folder is public
  and syndicated verbatim.
- Set `status: draft` to keep a post out of the feed until it is ready.
- **Regenerate `index.json`** in the same commit — that manifest is what the
  sites scrape. Run `python3 tools/press/build_press.py --write-index`
  (or add your post's entry by hand, newest first).

## Copy-paste instruction for agents

> At the end of this sprint/day/version/discovery, write a press report in
> `docs/press/YYYY-MM-DD-<slug>.md` in xirtus/soma, following
> `docs/press/TEMPLATE.md` and the rules in `docs/press/README.md`.
> Lead with what changed in plain language, give every number a receipt
> (run ID, model, hardware, link), label internal results as internal,
> include KILLs/dead ends, and set `audiences` to `xirtus.com`,
> `andreas.me`, or both. Commit it with the rest of the sprint's work;
> it appears on xirtus.com and andreas.me automatically via the press embed.
