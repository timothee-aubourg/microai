/* microAI: on install, keep a copy of every file of this site except the films, so every page opens when there is no network.
   The list is docs/sw-files.js, written by tools/build_sw_manifest.py. After that the network is still asked first,
   past the browser's own cache, so a reader who is online never gets an old page, nor a new page with an old script;
   the saved copy is only the fallback. */
importScripts('sw-files.js');
const CACHE = 'microai-v2-' + self.PRECACHE_VERSION;     // a changed file changes the name, so the old copies go
self.addEventListener('install', (e) => e.waitUntil(
  caches.open(CACHE).then((c) => Promise.all(self.PRECACHE_FILES.map((f) =>
    fetch(f, { cache: 'reload', credentials: 'same-origin' }).then((r) => { if (!r.ok) throw new Error(f); return c.put(f, r); })
  ))).then(() => self.skipWaiting())                       // any file missing leaves the install failed, never a half-saved site
));
self.addEventListener('activate', (e) => e.waitUntil(
  caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())
));
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  if (new URL(req.url).pathname.endsWith('.mp4')) return;    // films are asked for in pieces (Range), which the browser must do itself; they need the network
  e.respondWith(
    fetch(req.url, { cache: 'no-cache', credentials: 'same-origin' }).then((res) => {   // ask the server whether the file changed: a new release shows at once
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    }).catch(() => caches.match(req, { ignoreSearch: true }).then((hit) => hit || (req.mode === 'navigate' ? caches.match('index.html') : Response.error())))
  );
});
