// Soma press embed — scrapes docs/press/*.md straight from GitHub at page load.
// No build, no workflow, no site rebuild: a new press file in xirtus/soma
// appears on the site as soon as it is pushed to main.
//
// Usage on xirtus.com:
//   <div id="soma-press" data-site="xirtus.com" data-limit="5"></div>
//   <script src="https://cdn.jsdelivr.net/gh/xirtus/soma@main/docs/press/embed.js" defer></script>
// Usage on andreas.me: same, with data-site="andreas.me".
(function () {
  var el = document.getElementById("soma-press");
  if (!el) return;
  var site = el.getAttribute("data-site") || "";
  var limit = parseInt(el.getAttribute("data-limit") || "5", 10);
  var INDEX = "https://raw.githubusercontent.com/xirtus/soma/main/docs/press/index.json";
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  fetch(INDEX)
    .then(function (r) { return r.json(); })
    .then(function (feed) { return feed.posts; })
    .then(function (posts) {
      posts = posts.filter(function (p) {
        return p.status !== "draft" && (!site || p.audiences.indexOf(site) !== -1);
      }).sort(function (a, b) { return (b.date || "").localeCompare(a.date || ""); }).slice(0, limit);
      el.innerHTML = posts.map(function (p) {
        return '<article class="soma-press-item"><h3><a href="' + esc(p.url) + '">' +
          esc(p.title || "") + '</a></h3><p class="soma-press-date">' + esc(p.date || "") +
          "</p><p>" + esc(p.summary || "") + "</p></article>";
      }).join("");
    })
    .catch(function () { el.innerHTML = ""; });
})();
