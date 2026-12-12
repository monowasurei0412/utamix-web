// v4.21 録音した声に、ボイスチェンジャー2.0 をかける(ワーカー)。リアルタイムと同じ vfx-core.js を同じ 128 サンプルずつ使う
importScripts('vfx-core.js');
onmessage = e => { const m = e.data;
  try { const r = VFXC.processBuffer(m.x, m.sr, m.spec, { ctx: m.ctx, regions: m.regions, onProg: p => postMessage({ id: m.id, prog: p }) });
    postMessage({ id: m.id, L: r.L, R: r.R }, [r.L.buffer, r.R.buffer]); }
  catch (err) { postMessage({ id: m.id, error: String(err && err.message || err) }); } };
