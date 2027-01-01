/* prima la rete, cosi' gli aggiornamenti arrivano subito; senza rete si gioca con l'ultima copia */
const C='vento';
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{const q=e.request;if(q.method!='GET'||new URL(q.url).origin!=location.origin)return;
 e.respondWith(fetch(q).then(r=>{if(r.status==200){const c=r.clone();e.waitUntil(caches.open(C).then(k=>k.put(q,c)))}return r}).catch(()=>caches.match(q,{ignoreSearch:true}).then(r=>r||Response.error())))});
