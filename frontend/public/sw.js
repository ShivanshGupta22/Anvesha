const CACHE_NAME = 'anvexa-react-offline-v3';
const PACK_CACHE_PREFIX = 'anvexa-pack-';
const PACK_META_PREFIX = 'anvexa-pack-meta-';
const PACK_STAGING_PREFIX = 'anvexa-pack-staging-';
const ACTIVE_POINTER_URL = '/__anvexa_active_pack_version.json';
const SHELL = [
  '/',
  '/admin',
  '/manifest.webmanifest',
  '/icon.svg',
  '/worker_router.js',
];
const NETWORK_FIRST_PATHS = new Set(['/', '/admin', '/worker_router.js']);

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => Promise.allSettled(
        SHELL.map((url) => fetch(url, { cache: 'reload' }).then((res) => (res.ok ? cache.put(url, res) : undefined))),
      ))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys
          .filter((k) => {
            if (k === CACHE_NAME) return false;
            if (k.startsWith(PACK_META_PREFIX)) return false;
            if (k.startsWith(PACK_CACHE_PREFIX) && !k.startsWith(PACK_STAGING_PREFIX)) return false;
            return true;
          })
          .map((k) => caches.delete(k)),
      ))
      .then(() => self.clients.claim()),
  );
});

async function matchShellCache(req) {
  const cache = await caches.open(CACHE_NAME);
  return cache.match(req);
}

async function matchPhonePack(req, pathname) {
  const m = pathname.match(/^\/phone-pack\/([^/]+)\//);
  if (m) {
    const cityKey = m[1];
    const metaCacheName = `${PACK_META_PREFIX}${cityKey}`;
    if (await caches.has(metaCacheName)) {
      const metaCache = await caches.open(metaCacheName);
      const pResp = await metaCache.match(ACTIVE_POINTER_URL);
      if (pResp) {
        try {
          const ptr = await pResp.json();
          if (ptr && typeof ptr.cacheName === 'string' && await caches.has(ptr.cacheName)) {
            const vCache = await caches.open(ptr.cacheName);
            const hit = await vCache.match(req);
            if (hit) return hit;
          }
        } catch (_) {
          // fall through to legacy cache check
        }
      }
    }
    const cityCacheName = `${PACK_CACHE_PREFIX}${cityKey}`;
    if (await caches.has(cityCacheName)) {
      const cityCache = await caches.open(cityCacheName);
      const hit = await cityCache.match(req);
      if (hit) return hit;
    }
  }
  return matchShellCache(req);
}

function networkFirstWithCache(event, req, fallbackToRoot) {
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res.ok && res.status === 200) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
        }
        return res;
      })
      .catch(() => matchShellCache(req).then((hit) => {
        if (hit) return hit;
        if (fallbackToRoot) {
          return matchShellCache('/').then((home) => home || Response.error());
        }
        return Response.error();
      })),
  );
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Pass-through PMTiles range requests directly to the network/browser cache
  if (url.pathname.startsWith('/tiles/') || req.headers.has('range')) {
    return;
  }

  // Phone packs: network-first for manifest.json, cache-first for immutable chunks
  if (url.pathname.startsWith('/phone-pack/')) {
    if (req.cache === 'no-store' || req.cache === 'reload') {
      event.respondWith(fetch(req));
      return;
    }
    if (url.pathname.endsWith('/manifest.json')) {
      event.respondWith(
        fetch(req)
          .catch(() => matchPhonePack(req, url.pathname).then((hit) => hit || Response.error())),
      );
      return;
    }
    event.respondWith(
      matchPhonePack(req, url.pathname).then((hit) => hit || fetch(req)),
    );
    return;
  }

  // Exclude CSV exports and live place searches from API cache
  if (url.pathname.endsWith('/report.csv') || /\/api\/city\/[^/]+\/places\/search$/.test(url.pathname)) {
    return;
  }

  // Network-first for live JSON APIs with offline cache fallback scoped to CACHE_NAME
  if (url.pathname.startsWith('/api/')) {
    const isClosures = /\/api\/city\/[^/]+\/citizen\/closures$/.test(url.pathname);
    const shouldCache = req.cache !== 'no-store' || isClosures;
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok && res.status === 200 && shouldCache) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => matchShellCache(req).then((hit) => {
          if (hit) {
            if (!isClosures) return hit;
            const headers = new Headers(hit.headers);
            headers.set('X-Anvexa-Sw-Cache', '1');
            return new Response(hit.body, {
              status: hit.status,
              statusText: hit.statusText,
              headers,
            });
          }
          return new Response(
            JSON.stringify({ detail: 'Offline — no cached response' }),
            { status: 503, headers: { 'Content-Type': 'application/json' } },
          );
        })),
    );
    return;
  }

  // Network-first for app entry HTML and Web Worker router so updates ship immediately
  if (NETWORK_FIRST_PATHS.has(url.pathname)) {
    networkFirstWithCache(event, req, req.mode === 'navigate');
    return;
  }

  // Cache-first for /fonts/, /sprites/, and hashed assets scoped to CACHE_NAME
  event.respondWith(
    matchShellCache(req).then((hit) => {
      if (hit) return hit;
      return fetch(req)
        .then((res) => {
          if (res.ok && res.status === 200) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => {
          if (req.mode === 'navigate') {
            return matchShellCache('/').then((home) => home || Response.error());
          }
          return Response.error();
        });
    }),
  );
});
