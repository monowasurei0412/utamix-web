// オフラインでも開けるように、アプリのファイルをブラウザに保存する(音声は保存しない)
const C = 'utamix-86dfee213e5f', F = ["./", "index.html", "dsp.js", "mp3enc.js", "flacenc.js", "rec-worklet.js", "mic-worklet.js", "vfx-core.js", "vfx-offline.js", "manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-180.png"];
self.addEventListener('install', e => { e.waitUntil(caches.open(C).then(c => c.addAll(F)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => /^utamix-[0-9a-f]{12}$/.test(k) && k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => { if (e.request.method !== 'GET' || !e.request.url.startsWith(self.registration.scope)) return; e.respondWith(caches.open(C).then(c => c.match(e.request, { ignoreSearch: true })).then(r => r || fetch(e.request))); });
