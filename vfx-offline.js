/* 旧作業ファイルに記録された加工だけを再現する。 */
importScripts('vfx-core.js');
onmessage = e => { const m = e.data;
  try { const r = VFXC.processBuffer(m.x, m.sr, m.spec, { ctx: m.ctx, regions: m.regions, onProg: p => postMessage({ id: m.id, prog: p }) });
    postMessage({ id: m.id, L: r.L, R: r.R }, [r.L.buffer, r.R.buffer]); }
  catch (err) { postMessage({ id: m.id, error: String(err && err.message || err) }); } };
