// v4.19 マイク診断の測定（AudioWorklet）。音そのものは保存せず、約 46ms ごとの数値だけを画面に送る
//   ch ごと: サンプルピーク / 推定トゥルーピーク(4倍補間) / RMS / 音割れ(フルスケールに張りつく 3 サンプル以上の連続) / 50Hz 未満の振動 / 吹かれ(低域の急な増え方)
//   ハム: 50・60Hz と倍音(100・120・150・180Hz)の強さ(Goertzel)
class MicMeter extends AudioWorkletProcessor {
  constructor() {
    super(); this.N = 2048; this.n = 0; this.ch = 0; this.reset();
    this.hf = [50, 60, 100, 120, 150, 180]; this.lpS = [0, 0]; this.hist = [[0, 0, 0], [0, 0, 0]]; this.prevLf = [0, 0]; this.run = [0, 0];
  }
  reset() { this.pk = [0, 0]; this.tp = [0, 0]; this.ss = [0, 0]; this.clip = [0, 0]; this.lf = [0, 0]; this.zero = [0, 0]; this.dc = [0, 0]; this.lr = 0; this.g = null; }
  process(inputs) {
    const inp = inputs[0]; if (!inp || !inp.length) return true;
    const C = Math.min(2, inp.length); this.ch = C; if (!this.g) this.g = this.hf.map(() => [0, 0, 0]); // Goertzel(1ch目)
    const L = inp[0].length;
    for (let i = 0; i < L; i++) {
      for (let c = 0; c < C; c++) {
        const x = inp[c][i], a = x < 0 ? -x : x, h = this.hist[c];
        if (a > this.pk[c]) this.pk[c] = a; this.ss[c] += x * x; this.dc[c] += x; if (x === 0) this.zero[c]++;
        // 推定トゥルーピーク: 直前 4 点から 3 つの中間点を 3 次補間で(ITU の 4 倍オーバーサンプリングの目安。正確な値ではない)
        const p0 = h[0], p1 = h[1], p2 = h[2], p3 = x; for (const u of [0.25, 0.5, 0.75]) { const v = p1 + 0.5 * u * (p2 - p0 + u * (2 * p0 - 5 * p1 + 4 * p2 - p3 + u * (3 * (p1 - p2) + p3 - p0))), av = v < 0 ? -v : v; if (av > this.tp[c]) this.tp[c] = av; }
        h[0] = p1; h[1] = p2; h[2] = p3; if (a > this.tp[c]) this.tp[c] = a;
        // 音割れ: ほぼフルスケール(0.999 以上)が 3 サンプル以上続く所を 1 回と数える
        if (a >= 0.999) { if (++this.run[c] === 3) this.clip[c]++; } else this.run[c] = 0;
        const lp = this.lpS[c] += 0.0071 * (x - this.lpS[c]); this.lf[c] += lp * lp; // 50Hz 未満(1 次ローパス)
      }
      if (C > 1) this.lr += inp[0][i] * inp[1][i];
      const x0 = inp[0][i]; for (let k = 0; k < this.hf.length; k++) { const s = this.g[k], w = 2 * Math.cos(2 * Math.PI * this.hf[k] / sampleRate), q = x0 + w * s[0] - s[1]; s[1] = s[0]; s[0] = q; }
      if (++this.n === this.N) this.flush();
    }
    return true;
  }
  flush() {
    const N = this.n, C = this.ch, out = { t: currentTime, n: N, C, sr: sampleRate, ch: [] };
    for (let c = 0; c < C; c++) out.ch.push({ pk: this.pk[c], tp: this.tp[c], rms: Math.sqrt(this.ss[c] / N), clip: this.clip[c], lf: Math.sqrt(this.lf[c] / N), zero: this.zero[c] / N, dc: this.dc[c] / N });
    if (C > 1) out.corr = this.lr / Math.sqrt(this.ss[0] * this.ss[1] + 1e-20);
    out.hum = this.hf.map((f, k) => { const s = this.g[k], w = 2 * Math.cos(2 * Math.PI * f / sampleRate), p = s[0] * s[0] + s[1] * s[1] - w * s[0] * s[1]; return Math.sqrt(Math.max(0, p)) * 2 / N; }); // その周波数の振幅
    const lfNow = out.ch[0].lf; out.pop = lfNow > 0.05 && lfNow > this.prevLf[0] * 6 ? 1 : 0; this.prevLf[0] = lfNow; // 低域が急に増えた = 吹かれの目安
    this.port.postMessage(out); this.n = 0; this.reset();
  }
}
registerProcessor('micmeter', MicMeter);
