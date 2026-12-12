// v4.21 ボイスチェンジャー2.0 のリアルタイム処理（AudioWorklet）。先に vfx-core.js を addModule しておく
//  入力: マイク(1〜2ch。左右を混ぜてモノラルに) → VFXC.Engine → 出力: ステレオ
//  メッセージ: {spec} 設定 / {ctx} キー・テンポ / {mix} / {out} 出力音量(倍率) / {mute}
//  100ms ごとに {lv: {pkIn, pkOut, lat, clips, mode}} を返す(メーター・遅れの表示用)
class VfxProc extends AudioWorkletProcessor {
  constructor(o) {
    super(); const po = (o && o.processorOptions) || {};
    this.e = new VFXC.Engine(sampleRate, po.spec || { fx: [] }); this.e.out = po.out != null ? po.out : 0.5; Object.assign(this.e.ctx, po.ctx || {});
    this.x = new Float32Array(128); this.mute = false; this.cnt = 0; this.howl = 0; this.lastMode = 'init';
    this.port.onmessage = ev => { const d = ev.data || {};
      if (d.spec) this.lastMode = this.e.update(d.spec);
      if (d.ctx) Object.assign(this.e.ctx, d.ctx);
      if (d.mix != null) this.e.mix = d.mix;
      if (d.out != null) this.e.out = d.out;
      if (d.mute != null) this.mute = !!d.mute;
      if (d.measure) this.startMeasure(); };
  }
  // 遅れの実測(ループバック): 出力から短い音(10ms のスイープ)を 5 回出し、マイクに戻ってくるまでを録る。計算は画面側(相互相関)
  startMeasure() { const sr = sampleRate, B = Math.round(sr * 0.01), tpl = new Float32Array(B); for (let i = 0; i < B; i++) { const t = i / sr, f = 500 + (6000 - 500) * i / B; tpl[i] = 0.35 * Math.sin(2 * Math.PI * (500 * t + (6000 - 500) * t * t / (2 * 0.01))) * Math.sin(Math.PI * i / B); }
    this.ms = { tpl, at: [0.3, 0.65, 1.0, 1.35, 1.7].map(t => Math.round(t * sr)), rec: new Float32Array(Math.round(sr * 2.3)), n: 0 }; }
  process(inputs, outputs) {
    if (this.ms) { const inp = inputs[0], out = outputs[0], L = out[0], n = L.length, m = this.ms; // 測っている間は、声の処理を止めて、測る音だけを出す
      for (let i = 0; i < n; i++) { const k = m.n + i; let v = 0; for (const a of m.at) if (k >= a && k < a + m.tpl.length) v = m.tpl[k - a]; L[i] = v; if (out[1]) out[1][i] = v; if (k < m.rec.length) m.rec[k] = inp && inp[0] ? (inp.length > 1 ? (inp[0][i] + inp[1][i]) * 0.5 : inp[0][i]) : 0; }
      m.n += n; if (m.n >= m.rec.length) { this.port.postMessage({ meas: { rec: m.rec, tpl: m.tpl, at: m.at, sr: sampleRate } }, [m.rec.buffer]); this.ms = null; }
      return true; }
    const inp = inputs[0], out = outputs[0], L = out[0], R = out[1] || out[0], n = L.length, x = this.x;
    if (inp && inp.length) { const a = inp[0], b = inp.length > 1 ? inp[1] : null; for (let i = 0; i < n; i++) x[i] = b ? (a[i] + b[i]) * 0.5 : a[i]; } else x.fill(0);
    this.e.process(x, L, R, n);
    if (this.mute) { L.fill(0); if (R !== L) R.fill(0); }
    // ハウリング(スピーカーの音をマイクが拾って大きくなり続ける)の見はり: 入力が 0.5 秒以上ほぼ最大のまま → 自動で消音して知らせる
    let pk = 0; for (let i = 0; i < n; i++) { const v = Math.abs(x[i]); if (v > pk) pk = v; }
    this.howl = pk > 0.89 ? this.howl + n : Math.max(0, this.howl - n * 0.25); if (!this.mute && this.howl > sampleRate * 0.5) { this.mute = true; this.port.postMessage({ howl: true }); }
    if (++this.cnt >= Math.round(sampleRate / 128 / 10)) { this.cnt = 0; const e = this.e; this.port.postMessage({ lv: { pkIn: e.peakIn, pkOut: e.peakOut, lat: e.latency() + 128, clips: e.clips, mode: this.lastMode } }); e.peakOut = 0; }
    return true;
  }
}
registerProcessor('vfx', VfxProc);
