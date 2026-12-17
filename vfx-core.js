// ===== v4.21 ボイスチェンジャー2.0 の音声処理（DSP）エンジン =====
// リアルタイムのモニター(AudioWorklet: vfx-worklet.js)と、録音した声への書き出し(vfx-offline / node のテスト)で
// 同じこのコードを、同じ 128 サンプルずつの処理で使う。→ モニターで聴いた音と書き出した音が同じになる
// ・お手本の声の分析に任意で学習済みモデルの音程を参照。声の加工は信号処理
// ・処理するのは、選んだエフェクトだけ(チェーンに入っていない処理は作らない・動かさない)
// ・入力はモノラルの声、出力はステレオ
(function (root) {
  'use strict';
  const TAU = Math.PI * 2;
  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
  const dbg = d => Math.pow(10, d / 20);
  const midiOf = f => 69 + 12 * Math.log2(f / 440);
  const hzOf = m => 440 * Math.pow(2, (m - 69) / 12);
  // 決まった順で出る乱数(書き出しを何度しても同じ音になるように)
  function rng(seed) { let s = (seed >>> 0) || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }

  // ---------- 音階 ----------
  const SCALES = {
    chromatic: { label: 'クロマチック（12音すべて）', st: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] },
    major: { label: 'メジャー', st: [0, 2, 4, 5, 7, 9, 11] },
    minor: { label: 'マイナー（ナチュラル）', st: [0, 2, 3, 5, 7, 8, 10] },
    harmMinor: { label: 'ハーモニックマイナー', st: [0, 2, 3, 5, 7, 8, 11] },
    dorian: { label: 'ドリアン', st: [0, 2, 3, 5, 7, 9, 10] },
    mixolydian: { label: 'ミクソリディアン', st: [0, 2, 4, 5, 7, 9, 10] },
    penta: { label: 'メジャーペンタトニック', st: [0, 2, 4, 7, 9] },
    mpenta: { label: 'マイナーペンタトニック', st: [0, 3, 5, 7, 10] },
    blues: { label: 'ブルース', st: [0, 3, 5, 6, 7, 10] },
  };
  const NOTE = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  // key: 主音(0=C…11=B), scale: 上の名前 or 'custom', mask: カスタムのとき 12 音の on/off(12bit)
  function scaleSet(key, scale, mask) {
    const set = new Array(12).fill(false);
    if (scale === 'custom') { for (let i = 0; i < 12; i++) if (mask & (1 << i)) set[(key + i) % 12] = true; }
    else for (const s of (SCALES[scale] || SCALES.chromatic).st) set[((key | 0) + s) % 12] = true;
    if (!set.some(Boolean)) set.fill(true);
    return set;
  }
  function snapMidi(m, set) { // 音階の中で一番近い音
    const r = Math.round(m); let best = r, bd = 99;
    for (let d = -6; d <= 6; d++) { const c = r + d, pc = ((c % 12) + 12) % 12; if (!set[pc]) continue; const dd = Math.abs(m - c); if (dd < bd) { bd = dd; best = c; } }
    return best;
  }
  function scaleStep(n, steps, set) { // 音階の中で steps 音上(下)の音(ハモリ用)
    let c = n, k = 0; const dir = steps > 0 ? 1 : -1;
    while (k < Math.abs(steps)) { c += dir; if (set[((c % 12) + 12) % 12]) k++; if (Math.abs(c - n) > 24) break; }
    return c;
  }

  // ---------- 部品 ----------
  class Biquad { // RBJ のフィルタ(1チャンネル分)
    constructor(type, f, q, g, sr) { this.z1 = 0; this.z2 = 0; this.set(type, f, q, g, sr); }
    set(type, f, q, g, sr) {
      const w = TAU * clamp(f, 10, sr * 0.49) / sr, cw = Math.cos(w), sw = Math.sin(w), Q = q || 0.707, al = sw / (2 * Q), A = Math.pow(10, (g || 0) / 40);
      let b0, b1, b2, a0, a1, a2;
      switch (type) {
        case 'lp': b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = b0; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; break;
        case 'hp': b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = b0; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; break;
        case 'bp': b0 = al; b1 = 0; b2 = -al; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al; break;
        case 'peak': b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cw; a2 = 1 - al / A; break;
        case 'ls': { const s = 2 * Math.sqrt(A) * al; b0 = A * ((A + 1) - (A - 1) * cw + s); b1 = 2 * A * ((A - 1) - (A + 1) * cw); b2 = A * ((A + 1) - (A - 1) * cw - s); a0 = (A + 1) + (A - 1) * cw + s; a1 = -2 * ((A - 1) + (A + 1) * cw); a2 = (A + 1) + (A - 1) * cw - s; break; }
        case 'hs': { const s = 2 * Math.sqrt(A) * al; b0 = A * ((A + 1) + (A - 1) * cw + s); b1 = -2 * A * ((A - 1) + (A + 1) * cw); b2 = A * ((A + 1) + (A - 1) * cw - s); a0 = (A + 1) - (A - 1) * cw + s; a1 = 2 * ((A - 1) - (A + 1) * cw); a2 = (A + 1) - (A - 1) * cw - s; break; }
        default: b0 = 1; b1 = 0; b2 = 0; a0 = 1; a1 = 0; a2 = 0;
      }
      this.b0 = b0 / a0; this.b1 = b1 / a0; this.b2 = b2 / a0; this.a1 = a1 / a0; this.a2 = a2 / a0;
    }
    p(x) { const y = this.b0 * x + this.z1; this.z1 = this.b1 * x - this.a1 * y + this.z2; this.z2 = this.b2 * x - this.a2 * y; return y; }
  }
  class Delay { // 小数の遅れも使える遅延線
    constructor(n) { let s = 1; while (s < n + 4) s <<= 1; this.b = new Float32Array(s); this.m = s - 1; this.w = 0; }
    push(x) { this.b[this.w] = x; this.w = (this.w + 1) & this.m; }
    tap(d) { const p = this.w - 1 - d, i = Math.floor(p), f = p - i, a = this.b[i & this.m], b = this.b[(i + 1) & this.m]; return a + (b - a) * f; } // d サンプル前
  }
  const follow = (env, x, at, rl) => { const a = Math.abs(x); return a > env ? env + (a - env) * at : env + (a - env) * rl; };
  const coef = (ms, sr) => 1 - Math.exp(-1 / (Math.max(0.05, ms) * 0.001 * sr));

  // ---------- 音程の検出(YIN)と周期の位置(PSOLA 用) ----------
  // 入力を貯めながら、HOP ごとに音程を調べ、声の周期ごとの「山」の位置(エポック)を決めていく
  class Analyzer {
    constructor(sr, fmin, fmax) {
      this.sr = sr; this.D = sr > 32000 ? 2 : 1; this.fmin = fmin || 70; this.fmax = fmax || 1100;
      this.N = 1 << 16; this.M = this.N - 1; this.x = new Float32Array(this.N); this.n = 0; // n: これまでに入れたサンプル数
      this.lp = new Biquad('lp', 1000, 0.707, 0, sr); this.xl = new Float32Array(this.N); // 山さがし用(高い倍音で山がぶれないように)
      this.tmax = Math.ceil(this.sr / this.D / this.fmin); this.tmin = Math.floor(this.sr / this.D / this.fmax);
      this.W = this.tmax; this.dbuf = new Float32Array(this.W + this.tmax + 2); this.cmnd = new Float32Array(this.tmax + 2);
      this.HOP = 256; this.nextA = this.HOP; this.T = 0; this.voiced = false; this.ap = 1; this.f0 = 0; this.f0s = 0; this.vcount = 0;
      this.ep = []; this.lastEp = 0; // エポック: {t: 入力の位置(サンプル), T: その周期(サンプル), v: 有声か}
      this.Tmax = Math.ceil(sr / this.fmin); this.Tu = Math.round(sr * 0.004); // 無声のときの区切り(4ms)
    }
    push(s) {
      const i = this.n & this.M; this.x[i] = s; this.xl[i] = this.lp.p(s); this.n++;
      if (this.n >= this.nextA) { this.nextA += this.HOP; this.detect(); }
      this.mark();
    }
    detect() { // YIN(間引いて計算を軽く)
      const D = this.D, W = this.W, tmax = this.tmax, L = W + tmax, d = this.dbuf, end = this.n;
      if (end < L * D + 8) return;
      for (let k = 0; k < L; k++) { const j = end - (L - k) * D; let v = 0; for (let q = 0; q < D; q++) v += this.x[(j + q) & this.M]; d[k] = v / D; }
      let e = 0; for (let k = 0; k < W; k++) e += d[k] * d[k];
      if (e / W < 1e-7) { this.setUnv(); return; }
      const c = this.cmnd; c[0] = 1; let run = 0, best = -1;
      for (let tau = 1; tau <= tmax; tau++) {
        let s = 0; for (let k = 0; k < W; k++) { const df = d[k] - d[k + tau]; s += df * df; }
        run += s; c[tau] = run > 0 ? s * tau / run : 1;
      }
      for (let tau = Math.max(2, this.tmin); tau < tmax; tau++) if (c[tau] < 0.2 && c[tau] < c[tau - 1] && c[tau] <= c[tau + 1]) { best = tau; break; }
      if (best < 0) { let mv = 1; for (let tau = Math.max(2, this.tmin); tau < tmax; tau++) if (c[tau] < mv) { mv = c[tau]; best = tau; } if (mv > 0.45) { this.ap = mv; this.setUnv(); return; } }
      const a = c[best - 1], b = c[best], cc = c[best + 1], den = a - 2 * b + cc, off = den > 0 ? 0.5 * (a - cc) / den : 0;
      const T = (best + clamp(off, -0.5, 0.5)) * D; this.ap = b;
      // 急な 1 オクターブのとびを抑える(低い声・ハスキーな声で、周期を倍に読みちがえやすい)
      if (this.voiced && this.T > 0) { const r = T / this.T; if ((r > 1.85 && r < 2.15) || (r > 0.465 && r < 0.54)) { if (++this.jump < 3) return; } else this.jump = 0; }
      this.T = T; this.f0 = this.sr / T; this.vcount = this.voiced ? this.vcount + 1 : 1; this.voiced = true;
      const fc = clamp(this.f0 * 1.6, 90, 1400); if (!this.fc || Math.abs(fc / this.fc - 1) > 0.08) { this.fc = fc; this.lp.set('lp', fc, 0.6, 0, this.sr); } // 山さがし用の音を、ほぼ基音だけにする(倍音の山に移らないように)
    }
    setUnv() { this.voiced = false; this.vcount = 0; this.f0 = 0; this.jump = 0; }
    mark() { // 周期ごとの山の位置を決める(声が無い所は 4ms ごと)
      const n = this.n, T = this.voiced ? this.T : this.Tu;
      let next = this.lastEp + T; const need = next + T * 0.6; if (n < need + 2) return;
      if (this.voiced) { // 予想した位置のまわりで、いちばん大きい山
        const r = Math.round(T * 0.3); let bi = Math.round(next), bv = -1e9;
        for (let i = Math.round(next) - r; i <= Math.round(next) + r; i++) { const v = this.xl[i & this.M]; if (v > bv) { bv = v; bi = i; } }
        next = bi;
        if (this.smoothVoice) {
          // 山の頂点をサンプルの間まで推定。整数への丸めで倍音が揺れるのを防ぐ
          const a = this.xl[(bi-1) & this.M], b = this.xl[(bi+1) & this.M], curv = 2*bv-a-b;
          if (curv > 1e-10 && bv >= a && bv >= b) next += 0.5 * (b-a) / curv;
        }
      }
      if (next <= this.lastEp) next = this.lastEp + 1;
      this.ep.push({ t: next, T: Math.max(16, Math.min(this.Tmax, next - this.lastEp > 4 * T ? T : (next - this.lastEp + T) / 2)), v: this.voiced, f0: this.f0 }); this.lastEp = next;
      if (this.smoothVoice) {
        const e = this.ep[this.ep.length-1];
        e.strength = this.voiced ? clamp((0.44 - this.ap) / 0.25, 0, 1) : 0;
        if (this.voiced) {
          // 安定した母音では直近の山の間隔も使い、音程推定のわずかなずれを補う
          const span = Math.max(2, Math.min(6, Math.round(this.sr * 0.014 / T)));
          const prev = this.ep[this.ep.length-1-span];
          const period = prev && prev.v ? (next-prev.t)/span : 0;
          e.T = Math.abs(period/T - 1) < 0.012 ? period : T;
        }
      }
      if (this.ep.length > 256) this.ep.splice(0, 128);
    }
    nearest(t) { // 位置 t にいちばん近い山
      const E = this.ep; let lo = 0, hi = E.length - 1; if (hi < 0) return null;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (E[m].t < t) lo = m; else hi = m; }
      return Math.abs(E[lo].t - t) <= Math.abs(E[hi].t - t) ? E[lo] : E[hi];
    }
    at(i) { return this.x[i & this.M]; }
  }

  // ---------- PSOLA で声の高さ・声の太さ(フォルマント)を変える(1 声ぶん) ----------
  // 声の周期の山に合わせて 2 周期ぶんの粒を切り出し、新しい間隔で重ねる。粒の長さを縮める/伸ばすと声の太さが変わる
  class Psola {
    constructor(an, lat) { this.an = an; this.lat = lat; this.N = 1 << 15; this.M = this.N - 1; this.acc = new Float32Array(this.N); this.so = 0; this.started = false; this.lastTo = 0; }
    // ratio(t): 出力位置 t での 高さの倍率、fmt: 声の太さの倍率(>1 で細く・明るく)
    render(n0, len, out, ratioFn, fmt, uvRatio, uvGain) {
      const an = this.an, base = n0 - this.lat; // base: 出力の 0 番が対応する入力の位置
      if (!this.started) { this.so = base; this.started = true; }
      for (;;) { // 粒の左端がこのブロックの終わりより前にあるものは、いま重ねておく(読み出した後に書くと欠ける)
        const e = an.nearest(this.so); if (!e) { this.so = base + len; this.cont = false; break; }
        const f = clamp(fmt, 0.5, 2), G = Math.max(8, Math.round(e.T / f)); // G: 半分の粒の長さ(出力側)
        if (!this.cont && this.so - G < base) { this.so = base + G; this.cont = true; continue; } // 鳴りはじめは、粒の左半分が欠けない位置から(プチッと鳴らない)
        if (this.so - G >= base + len) break;
        const T = e.T, r = e.v ? ratioFn(this.so, e) : (uvRatio || 1);
        const nm = Math.min(1, f / clamp(r, 0.25, 4)) * (f < 1 ? Math.sqrt(f) : 1) * (e.v || uvGain == null ? 1 : uvGain); // 粒が重なるほど大きくなる分を戻す(高さを上げたとき・太くしたとき)
        const offset = an.smoothVoice ? Math.round(this.so) - this.so : 0;
        for (let k = -G; k <= G; k++) {
          const w = 0.5 + 0.5 * Math.cos(Math.PI * (k + offset) / G), src = e.t + (k + offset) * f, i = Math.floor(src), fr = src - i;
          if (an.smoothVoice) {
            const a = an.at(i-1), b = an.at(i), c = an.at(i+1), d = an.at(i+2);
            const v = b + 0.5*fr*((c-a) + fr*((2*a-5*b+4*c-d) + fr*(3*(b-c)+d-a)));
            const pos = Math.round(this.so) + k;
            if (pos >= base) this.acc[pos & this.M] += v * w * nm;
            continue;
          }
          const a = an.at(i), b = an.at(i + 1), v = (a + (b - a) * fr) * w * nm, o = Math.round(this.so) + k;
          if (o < base) continue; this.acc[o & this.M] += v;
        }
        this.so += Math.max(8, T / clamp(r, 0.25, 4));
      }
      for (let i = 0; i < len; i++) { const j = (base + i) & this.M; out[i] = this.acc[j]; this.acc[j] = 0; }
    }
  }

  // 高さを保つ声色変換。位相と倍音の位置を残し、響きの山だけを移す。
  // 4 枚の窓を重ねる。モニター中は作業用配列を使い回す。
  class Timbre {
    constructor(sr) {
      const N = this.N = sr > 64000 ? 2048 : sr > 32000 ? 1024 : 512;
      this.sr = sr; this.next = -3 * N / 4;
      for (const k of ['re','im','win','cos','sin','sum','env','gain']) this[k] = new Float64Array(N);
      this.acc = new Float32Array(4 * N);
      for (let i = 0; i < N; i++) {
        this.win[i] = Math.sin(Math.PI * i / N);
        this.cos[i] = Math.cos(TAU * i / N); this.sin[i] = Math.sin(TAU * i / N);
      }
    }
    fft(sign) {
      const { N, re, im, cos, sin } = this;
      for (let i = 1, j = 0; i < N; i++) {
        let bit = N >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
        if (i < j) { const a = re[i], b = im[i]; re[i] = re[j]; im[i] = im[j]; re[j] = a; im[j] = b; }
      }
      for (let h = 1; h < N; h *= 2) for (let i = 0; i < N; i += 2 * h) {
        for (let j = i, k = 0; j < i + h; j++, k += N / (2 * h)) {
          const t = j + h, c = cos[k], s = sign * sin[k];
          const a = re[t] * c - im[t] * s, b = re[t] * s + im[t] * c;
          re[t] = re[j] - a; im[t] = im[j] - b; re[j] += a; im[j] += b;
        }
      }
    }
    // 200Hz ごとの響き。音量の違いは取り除く
    shape(dst, pitch) {
      const { N, re, im, sr, sum } = this;
      for (let i = 0; i <= N / 2; i++) sum[i+1] = sum[i] + Math.sqrt(re[i] ** 2 + im[i] ** 2);
      const r = Math.max(2, Math.round(clamp(0.65 * pitch, 130, 420) * N / sr));
      let peak = -Infinity;
      for (let i = 0; i < 40; i++) {
        const k = Math.round((i + 1) * 200 * N / sr);
        const a = Math.max(1, k - r), b = Math.min(N / 2 + 1, k + r + 1);
        dst[i] = Math.log(Math.max(1e-7, (sum[b] - sum[a]) / (b - a)));
        peak = Math.max(peak, dst[i]);
      }
      // 帯域の狭い録音の無音部分に平均が引きずられないよう、強い帯域を基準にする
      for (let i = 0; i < 40; i++) dst[i] = Math.max(-5, dst[i] - peak);
    }
    match(ep) {
      this.shape(this.current, ep.f0);
      const { current, profile, delta, weights } = this;
      let total = 0;
      for (let j = 0; j < profile.length; j++) {
        const w = Math.exp(-Math.min(60, distance(current, profile[j]) / 5));
        weights[j] = w; total += w;
      }
      for (let i = 0; i < 40; i++) {
        let target = 0;
        for (let j = 0; j < profile.length; j++) target += weights[j] * profile[j][i];
        if (this.target) this.target[i] += (target / total - this.target[i]) * (this.lastF ? 0.34 : 1);
        const d = clamp(target / total - current[i], -1.65, 1.65);
        delta[i] += (d - delta[i]) * 0.38;
      }
    }
    /* お手本の帯域ごとの強さから一周期を作る。窓の中心で位相をつなぎ、元の歌の抑揚と音量を保つ。 */
    rebuild(ep, fmt, power) {
      const { N, sr, win, re, source, target } = this;
      const f = ep.f0, step = f / sr;
      if (!(f >= 40 && f <= 1100 && power > 1e-8 && ep.strength > 0)) { this.lastF = 0; return; }
      this.phase = this.lastF ? (this.phase + (this.lastF + f) * N / (8 * sr)) % 1 : 0;
      this.lastF = f;
      const a = source.re, b = source.im;
      a.fill(0); b.fill(0);
      let sum = 0;
      for (let h = 1; h <= 64 && h * f < Math.min(8000, sr * 0.45); h++) {
        const pos = clamp(h * f / fmt / 200 - 1, 0, 38.999), k = Math.floor(pos);
        const amp = Math.exp(target[k] + (target[k+1]-target[k])*(pos-k)) * Math.min(1,(8000-h*f)/1800);
        const angle = -1.35 * h * Math.log(h);
        a[h] = a[N-h] = amp * Math.cos(angle);
        b[h] = amp * Math.sin(angle); b[N-h] = -b[h];
        sum += amp*amp;
      }
      source.fft(1);
      const mix = 0.78 * this.amount * ep.strength, gain = Math.sqrt(2 * power / Math.max(sum,1e-12));
      for (let i = 0; i < N; i++) {
        const t = N * (this.phase + (i - N/2)*step), j = Math.floor(t);
        const v = a[j & (N-1)] * (1-t+j) + a[(j+1) & (N-1)] * (t-j);
        re[i] = re[i]*(1-mix) + mix * gain * v * win[i];
      }
    }
    frame(an, start, fmt) {
      const { N, re, im, win, sum, env, gain, sr, acc } = this, H = N / 2, hz = sr / N;
      const ep = an.nearest(start + H), voiced = ep && ep.v && (fmt !== 1 || this.profile);
      if (an.smoothVoice && !voiced) {
        this.prevGain.fill(1);
        if (this.delta) this.delta.fill(0); this.lastF = 0;
      }
      for (let i = 0; i < N; i++) re[i] = start + i < 0 ? 0 : an.at(start + i) * win[i];
      if (voiced) {
        im.fill(0); this.fft(-1);
        if (this.profile) this.match(ep);
        // 振幅の移動平均を 2 回かけ、声の高さに応じて倍音の細かい山をならす
        const radius = Math.max(2, Math.round(clamp(ep.f0 * 0.55, 100, 420) / hz));
        for (let k = 0; k <= H; k++) env[k] = Math.sqrt(re[k] ** 2 + im[k] ** 2);
        for (let pass = 0; pass < 2; pass++) {
          for (let k = 0; k <= H; k++) sum[k + 1] = sum[k] + env[k];
          for (let k = 0; k <= H; k++) {
            const a = Math.max(0, k - radius), b = Math.min(H + 1, k + radius + 1);
            env[k] = (sum[b] - sum[a]) / (b - a);
          }
        }
        let before = 0, after = 0;
        // 保持音はゆっくり追い、子音・息に移るときは素早く元に戻す
        const follow = an.smoothVoice ? 1 - Math.exp(-N / (4 * sr * 0.019)) : 1;
        for (let k = 1; k < H; k++) {
          const src = Math.min(H - 1, k / fmt), j = Math.floor(src);
          const target = env[j] + (env[j + 1] - env[j]) * (src - j);
          const weight = clamp((k * hz - 120) / 250, 0, 1) * clamp((8500 - k * hz) / 3000, 0, 1);
          let ratio = (target + 0.001) / (env[k] + 0.001);
          if (this.profile) {
            const pos = clamp(src * hz / 200 - 1, 0, 38.999), lo = Math.floor(pos);
            ratio *= Math.exp(this.amount * (this.delta[lo] + (this.delta[lo+1] - this.delta[lo]) * (pos - lo)));
          }
          let g = 1 + weight * (clamp(ratio, 0.2, 5) - 1);
          if (an.smoothVoice) {
            const prev = this.prevGain[k];
            const targetGain = 1 + ep.strength * (clamp(g, 0.28, 3.6) - 1);
            g = this.prevGain[k] = prev + (targetGain-prev) * (ep.strength < 0.5 ? 0.68 : follow);
          }
          gain[k] = g;
          const power = re[k] ** 2 + im[k] ** 2; before += power; after += power * g * g;
        }
        const norm = clamp(Math.sqrt((before + 1e-8) / (after + 1e-8)), 0.55, 1.8);
        for (let k = 1; k < H; k++) {
          const g = gain[k] * norm; re[k] *= g; im[k] *= g; re[N-k] *= g; im[N-k] *= g;
        }
        this.fft(1);
        if (this.source && this.amount > 0) this.rebuild(ep, fmt, before);
      }
      const scale = voiced ? 0.5 / N : 0.5;
      for (let i = 0; i < N; i++) acc[(start + i) & (acc.length - 1)] += re[i] * win[i] * scale;
    }
    render(an, base, n, out, fmt) {
      const acc = this.acc;
      while (this.next < base + n) { this.frame(an, this.next, fmt); this.next += this.N / 4; }
      for (let i = 0; i < n; i++) { const j = (base + i) & (acc.length - 1); out[i] = acc[j]; acc[j] = 0; }
    }
  }

  function distance(a, b) {
    let d = 0;
    for (let i = 0; i < 40; i++) d += (a[i] - b[i]) ** 2 * (i < 16 ? 1 : 0.25);
    return d;
  }
  // お手本を母音などの響きで分類する。残すのは各組の平均だけで、言葉の順序や波形は含まない
  function learnTone(x, sr, guide) {
    const t = new Timbre(sr), frames = [], an = guide ? null : new Analyzer(sr, 55, 1100);
    const step = Math.round(sr * 0.016);
    let peak = 0;
    for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
    for (let pos = t.N; pos <= x.length; pos += step) {
      const k = guide ? Math.floor((pos - t.N / 2) / (sr * guide.hopSec)) : 0;
      if (an) while (an.n < pos) an.push(x[an.n]);
      const pitch = guide ? guide.pitch[k] : an.f0;
      if (!(pitch >= 50 && pitch <= 1100) || (guide && !(guide.conf[k] > 0.65))) continue;
      let power = 0;
      for (let i = 0; i < t.N; i++) { const s = x[pos - t.N + i]; power += s * s; t.re[i] = s * t.win[i]; }
      if (power < t.N * Math.max(1e-8, peak * peak * 0.0004)) continue;
      t.im.fill(0); t.fft(-1);
      const v = new Float64Array(40); t.shape(v, pitch); frames.push(v);
    }
    if (frames.length < 32) return null;
    const centers = Array.from({ length: 8 }, (_, j) => Array.from(frames[Math.floor((j + 0.5) * frames.length / 8)]));
    for (let pass = 0; pass < 10; pass++) {
      const sums = centers.map(() => new Float64Array(40)), count = new Uint32Array(8);
      for (const v of frames) {
        let best = Infinity, index = 0;
        for (let j = 0; j < 8; j++) { const d = distance(v, centers[j]); if (d < best) { best = d; index = j; } }
        count[index]++;
        for (let i = 0; i < 40; i++) sums[index][i] += v[i];
      }
      for (let j = 0; j < 8; j++) if (count[j]) for (let i = 0; i < 40; i++) centers[j][i] = sums[j][i] / count[j];
    }
    return centers.map(c => c.map(v => Math.round(v * 1000) / 1000));
  }

  // ---------- エフェクト(モジュール) ----------
  // どれも process(L, R, n, ctx) でその場の値を書きかえる。latency: 遅れ(サンプル) → 乾いた音(Dry)も同じだけ遅らせて混ぜる
  const MODS = {};
  const def = (type, o) => { MODS[type] = o; };

  // 音程補正・高さ・声の太さ・オクターブ・ロボット(平らに)
  def('tune', {
    label: '音程（補正・高さ・声の太さ）', pitch: true,
    live: ['mode', 'key', 'scale', 'mask', 'amount', 'speed', 'humanize', 'vibrato', 'glide', 'shift', 'formant', 'fmtFollow', 'robotNote', 'blend'],
    params: { mode: 'snap', key: -1, scale: 'major', mask: 4095, amount: 1, speed: 0, humanize: 0, vibrato: 0, glide: 0, shift: 0, formant: 0, fmtFollow: 0, robotNote: -1, quality: 'balance' },
    make(sr, p) {
      const fmin = p.quality === 'low' ? 100 : p.quality === 'high' ? 55 : 65; // 低遅延優先: 100Hz より低い声は調べない(遅れが約 3 割へる)
      const an = new Analyzer(sr, fmin, 1100), f = Math.pow(2, (p.formant || 0) / 12) * (p.fmtFollow ? Math.pow(2, (p.shift || 0) / 12 * p.fmtFollow) : 1), lat = Math.ceil(an.Tmax * (1.7 + 1 / Math.min(1, clamp(f, 0.5, 2)))) + 128, ps = new Psola(an, lat); // 遅れ: 音程を調べる分 + 粒の長さの分
      const st = { an, ps, lat, cur: 0, slow: 0, held: -1, out: new Float32Array(128), lastSnap: -1, snapAge: 0, voicedPrev: false, lastSo: 0, lastF: 0, lastV: null };
      an.smoothVoice = !!p.smoothVoice;
      if (p.envelope) {
        const t = st.tone = new Timbre(sr); st.lat = st.ps.lat = Math.max(st.lat, t.N);
        if (an.smoothVoice) t.prevGain = new Float64Array(t.N / 2).fill(1);
        st.toneOut = new Float32Array(128); st.toneMix = p.shift ? 0 : 1;
        if (Array.isArray(p.profile) && p.profile.length === 8 && p.profile.every(a => Array.isArray(a) && a.length === 40 && a.every(v => Number.isFinite(v) && Math.abs(v) < 40))) {
          if (p.rebuild && an.smoothVoice) { t.target = new Float64Array(40); t.source = new Timbre(sr); }
          t.profile = p.profile; t.current = new Float64Array(40); t.delta = new Float64Array(40); t.weights = new Float64Array(8);
        }
      }
      return st;
    },
    latency: st => st.lat,
    process(st, p, L, R, n, ctx) {
      const an = st.an, sr = an.sr, out = st.out;
      for (let i = 0; i < n; i++) an.push((L[i] + R[i]) * 0.5);
      const set = scaleSet(p.key < 0 ? (ctx.key != null ? ctx.key : 0) : p.key, p.key < 0 && ctx.scale ? ctx.scale : p.scale, p.mask), shift = p.shift || 0;
      const fmt = Math.pow(2, (p.formant || 0) / 12) * (p.fmtFollow ? Math.pow(2, shift / 12 * p.fmtFollow) : 1);
      if (st.tone) {
        st.tone.amount = clamp(p.blend == null ? 1 : p.blend, 0, 1);
        st.tone.render(an, an.n - n - st.lat, n, st.toneOut, clamp(fmt, 0.5, 2));
      }
      // 粒(1 周期)ごとに、その周期の高さから目標を決めて、なめらかに追いかける(出力の時間と高さがずれない)
      const ctl = (so, e) => {
        const dt = st.lastSo ? Math.max(0, (so - st.lastSo) / sr) : 0; st.lastSo = so;
        const m = midiOf(e.f0 > 0 ? e.f0 : 200);
        st.slow = st.voicedPrev ? st.slow + (m - st.slow) * (1 - Math.exp(-dt / 0.12)) : m; // ゆっくりした高さ(ビブラートを抜いたもの)
        let target = m;
        if (p.mode === 'snap') {
          const base = p.vibrato > 0 ? st.slow : m; let sn = snapMidi(base, set);
          if (st.lastSnap >= 0 && sn !== st.lastSnap && st.voicedPrev && Math.abs(base - st.lastSnap) < 0.62) sn = st.lastSnap; // 境目でばたつかない(のりしろ)
          if (sn !== st.lastSnap) { st.snapAge = 0; st.lastSnap = sn; } else st.snapAge += dt;
          const hum = p.humanize > 0 ? clamp(st.snapAge / 0.6, 0, 1) * p.humanize : 0; // 長くのばした音は、元の揺れを少し残す
          target = m + (sn + (m - base) * p.vibrato - m) * p.amount * (1 - hum * 0.7);
        } else if (p.mode === 'flat') { // ロボット: 1 つの高さに平らにする(robotNote < 0 なら、いまの音階の音で止める)
          let h; if (p.robotNote >= 0) h = p.robotNote; else { if (st.held < 0 || !st.voicedPrev || Math.abs(st.slow - st.held) > 2.5) st.held = snapMidi(st.slow, set); h = st.held; }
          target = m + (h - m) * p.amount;
        }
        const want = target + shift - m;
        if (!st.voicedPrev) st.cur = want; // 声の出だしは、すぐ合わせる
        else { const tc = p.speed <= 0 ? 0 : p.speed / 1000, tg = p.glide > 0 && Math.abs(want - st.cur) > 0.5 ? Math.max(tc, p.glide / 1000) : tc; st.cur += (want - st.cur) * (tg <= 0 ? 1 : 1 - Math.exp(-dt / tg)); }
        st.voicedPrev = true; st.lastF = hzOf(m + st.cur); st.lastV = so;
        return Math.pow(2, st.cur / 12);
      };
      st.ps.render(an.n - n, n, out, ctl, fmt, 1); // 声の無い所(子音)は高さを変えない → 子音がつぶれない
      if (p.clearSpeech) {
        const base = an.n - n - st.lat, rate = 1 / (0.006 * sr);
        let wet = st.voicing || 0;
        for (let i = 0; i < n; i++) {
          const ep = an.nearest(base + i);
          wet = clamp(wet + (ep && ep.v ? rate : -rate), 0, 1);
          out[i] = out[i] * wet + an.at(base + i) * (1 - wet);
        }
        st.voicing = wet;
      }
      // 高さのつまみがゼロをまたいでも、解析や出力の時刻をリセットしない
      if (st.tone) {
        const step = (shift ? -1 : 1) / (sr * 0.012);
        for (let i = 0; i < n; i++) {
          st.toneMix = clamp(st.toneMix + step, 0, 1);
          out[i] += (st.toneOut[i] - out[i]) * st.toneMix;
        }
      }
      if (st.lastV != null && an.n - n - st.ps.lat - st.lastV > sr * 0.03) { st.voicedPrev = false; ctx.voiced = false; ctx.f0 = 0; } else if (st.lastF) { ctx.voiced = true; ctx.f0 = st.lastF; }
      for (let i = 0; i < n; i++) { L[i] = out[i]; R[i] = out[i]; }
      ctx.pitchSt = st.cur;
    }
  });

  // ハモリ(音階に合わせた 3 度・5 度・オクターブ)と重ね声
  def('harm', {
    label: 'ハモリ', pitch: true,
    live: ['key', 'scale', 'mask', 'formantKeep', 'voices'],
    params: { voices: [{ steps: 2, semi: 0, pan: -0.4, gain: 0.7 }], key: -1, scale: 'major', mask: 4095, formantKeep: 1, quality: 'balance' },
    make(sr, p) {
      const an = new Analyzer(sr, p.quality === 'low' ? 100 : 65, 1100), lat = Math.ceil(an.Tmax * (1.7 + (p.formantKeep ? 1 : 2))) + 128;
      return { an, lat, vs: p.voices.map(() => ({ ps: new Psola(an, lat), cur: 0, o: new Float32Array(128) })), dl: new Delay(lat + 256), mono: new Float32Array(128) };
    },
    latency: st => st.lat,
    process(st, p, L, R, n, ctx) {
      const an = st.an; for (let i = 0; i < n; i++) { const m = (L[i] + R[i]) * 0.5; st.mono[i] = m; an.push(m); }
      const set = scaleSet(p.key < 0 ? (ctx.key != null ? ctx.key : 0) : p.key, p.key < 0 && ctx.scale ? ctx.scale : p.scale, p.mask);
      p.voices.forEach((v, k) => {
        const s = st.vs[k]; if (!s) return;
        const ctl = (so, e) => { const m = midiOf(e.f0 > 0 ? e.f0 : 200); let sn = snapMidi(m, set); if (s.sn != null && sn !== s.sn && Math.abs(m - s.sn) < 0.62) sn = s.sn; s.sn = sn; // 歌っている音から、音階どおりに上(下)の音へ
          const tg = v.semi ? sn + v.semi : scaleStep(sn, v.steps, set), want = tg - m; s.cur = s.on ? s.cur + (want - s.cur) * 0.35 : want; s.on = so; return Math.pow(2, s.cur / 12); };
        s.ps.render(an.n - n, n, s.o, ctl, p.formantKeep ? 1 : Math.pow(2, s.cur / 12), 1, 0.12); // 子音はハモリ側では小さく(子音が二重にならない)
      });
      for (let i = 0; i < n; i++) { st.dl.push(st.mono[i]); const d = st.dl.tap(st.lat); let l = d, rr = d;
        p.voices.forEach((v, k) => { const s = st.vs[k]; if (!s) return; const g = v.gain, pl = Math.cos((v.pan + 1) * Math.PI / 4), pr = Math.sin((v.pan + 1) * Math.PI / 4); l += s.o[i] * g * pl * 1.41; rr += s.o[i] * g * pr * 1.41; });
        L[i] = l; R[i] = rr; }
    }
  });

  // 重ね声(ダブル・コーラス・ユニゾン): 15ms 以上ずらし、ゆっくり揺らして、くし形の音の欠け(コムフィルター)を避ける
  def('ensemble', {
    label: '重ね声（ダブル・コーラス）',
    live: ['delay', 'spread', 'depth', 'rate', 'width', 'gain', 'detune', 'dry'],
    params: { voices: 2, delay: 22, spread: 14, depth: 3, rate: 0.35, width: 1, gain: 0.7, detune: 8, hp: 150, dry: 1 },
    make(sr, p) { const R0 = rng(7); return { dl: new Delay(Math.ceil(sr * 0.12)), ph: Array.from({ length: 8 }, () => R0() * TAU), ph2: Array.from({ length: 8 }, () => R0() * TAU), hp: Array.from({ length: 8 }, () => new Biquad('hp', p.hp, 0.7, 0, sr)), ap: Array.from({ length: 8 }, (_, k) => new Biquad('peak', 1800 + 900 * k, 2, k % 2 ? -3 : 3, sr)), sr }; },
    process(st, p, L, R, n) {
      const sr = st.sr, V = Math.max(1, Math.min(8, p.voices | 0));
      for (let i = 0; i < n; i++) {
        const x = (L[i] + R[i]) * 0.5; st.dl.push(x); let l = 0, r = 0;
        for (let k = 0; k < V; k++) {
          st.ph[k] += TAU * p.rate * (0.7 + 0.15 * k) / sr; st.ph2[k] += TAU * 0.11 * (1 + 0.3 * k) / sr;
          const base = p.delay + p.spread * (V > 1 ? k / (V - 1) - 0.5 : 0) * 2, dly = (base + p.depth * Math.sin(st.ph[k]) + p.detune * 0.08 * Math.sin(st.ph2[k])) * sr / 1000;
          let y = st.hp[k].p(st.dl.tap(Math.max(sr * 0.012, dly))); y = st.ap[k].p(y);
          const pan = V > 1 ? (k / (V - 1) * 2 - 1) * p.width : (k % 2 ? 1 : -1) * p.width * 0.6, pl = Math.cos((pan + 1) * Math.PI / 4), pr = Math.sin((pan + 1) * Math.PI / 4);
          l += y * pl; r += y * pr;
        }
        const g = p.gain * 1.41 / Math.sqrt(V); L[i] = L[i] * p.dry + l * g; R[i] = R[i] * p.dry + r * g;
      }
    }
  });

  // ボコーダー: 声をいくつもの帯域に分けて、それぞれの大きさで電子音(キャリア)の同じ帯域を鳴らす
  def('vocoder', {
    label: 'ボコーダー', pitch: true,
    live: ['carrier', 'octave', 'chord', 'clarity', 'follow', 'note', 'gain'],
    params: { bands: 20, carrier: 'saw', octave: 0, chord: 0, clarity: 0.35, lo: 90, hi: 9000, release: 40, follow: 1, note: -1, gain: 1 },
    make(sr, p) {
      const B = clamp(p.bands | 0, 4, 40), st = { sr, B, m: [], c: [], env: new Float32Array(B), ph: [0, 0.31, 0.67, 0.13], an: null, f0: 220, noise: rng(11), hp: new Biquad('hp', 4500, 0.7, 0, sr), hp2: new Biquad('hp', 4500, 0.7, 0, sr), uv: 0, eAll: 0, gl: 0, bw: [] };
      for (let b = 0; b < B; b++) { const f = p.lo * Math.pow(p.hi / p.lo, (b + 0.5) / B), q = 1 / (Math.pow(p.hi / p.lo, 1 / B) - 1) * 1.2; st.m.push([new Biquad('bp', f, q, 0, sr), new Biquad('bp', f, q, 0, sr)]); st.c.push([new Biquad('bp', f, q, 0, sr), new Biquad('bp', f, q, 0, sr)]); st.bw.push(Math.sqrt(q)); }
      st.at = coef(3, sr); st.rl = coef(p.release, sr); st.an = new Analyzer(sr, 70, 1100); return st;
    },
    process(st, p, L, R, n, ctx) {
      const sr = st.sr, B = st.B;
      for (let i = 0; i < n; i++) {
        const x = (L[i] + R[i]) * 0.5; st.an.push(x);
        // キャリアの高さ: 前の「音程」で決めた高さ → 無ければ自分で調べた高さ
        let f = p.note >= 0 ? hzOf(p.note) : ctx.voiced && ctx.f0 > 0 ? ctx.f0 : st.an.voiced ? st.an.f0 : st.f0;
        if (p.follow && p.note < 0 && !(ctx.voiced && ctx.f0 > 0) && st.an.voiced && ctx.key != null) f = hzOf(snapMidi(midiOf(f), scaleSet(ctx.key, ctx.scale || 'major', 4095)));
        f *= Math.pow(2, p.octave); st.f0 += (f - st.f0) * 0.01;
        // のこぎり波(帯域制限 polyBLEP)・矩形波・スーパーソウ・雑音
        const sawAt = (k, fr) => { let ph = st.ph[k] += fr / sr; if (ph >= 1) { ph -= 1; st.ph[k] = ph; } const dt = fr / sr; let v = 2 * ph - 1; if (ph < dt) { const t = ph / dt; v -= t + t - t * t - 1; } else if (ph > 1 - dt) { const t = (ph - 1) / dt; v -= t * t + t + t + 1; } return v; };
        let car;
        if (p.carrier === 'noise') car = st.noise() * 2 - 1;
        else if (p.carrier === 'super') car = (sawAt(0, st.f0) + sawAt(1, st.f0 * 1.007) + sawAt(2, st.f0 * 0.993)) * 0.5;
        else if (p.carrier === 'square') { const a = sawAt(0, st.f0), b = sawAt(1, st.f0); st.ph[1] = (st.ph[0] + 0.5) % 1; car = (a - b) * 0.5; }
        else car = sawAt(0, st.f0);
        if (p.chord) car = car * 0.6 + sawAt(3, st.f0 * Math.pow(2, (p.chord > 0 ? 7 : 4) / 12)) * 0.4; // 5度(または3度)を重ねる
        let y = 0;
        for (let b = 0; b < B; b++) { const mv = st.m[b][1].p(st.m[b][0].p(x)); st.env[b] = follow(st.env[b], mv, st.at, st.rl); y += st.c[b][1].p(st.c[b][0].p(car)) * st.env[b] * st.bw[b]; }
        // 明瞭さ: 子音(サ行など高い音)は元の声を少し通す → 歌詞が聞き取れる
        const hx = st.hp2.p(st.hp.p(x));
        y = y * 3.2 * p.gain + hx * p.clarity * 1.6;
        L[i] = y; R[i] = y;
      }
    }
  });

  // 声の響き(LPC)を取り出して、電子音(トークボックス風)や息(ささやき)で鳴らす
  function lpcFrame(buf, order, out) { // 自己相関 → Levinson
    const N = buf.length, r = new Float64Array(order + 1);
    for (let k = 0; k <= order; k++) { let s = 0; for (let i = k; i < N; i++) s += buf[i] * buf[i - k]; r[k] = s * (k ? Math.exp(-0.5 * Math.pow(0.008 * k, 2)) : 1.0001); }
    if (r[0] < 1e-9) { out.fill(0); return 0; }
    const a = out; a.fill(0); a[0] = 1; let e = r[0]; const tmp = new Float64Array(order + 1);
    for (let i = 1; i <= order; i++) { let acc = r[i]; for (let j = 1; j < i; j++) acc += a[j] * r[i - j]; const k = -acc / e; tmp.set(a); for (let j = 1; j < i; j++) a[j] = tmp[j] + k * tmp[i - j]; a[i] = k; e *= 1 - k * k; if (e <= 0) { e = 1e-9; break; } }
    return e;
  }
  def('lpc', {
    label: '声の響きで鳴らす（トークボックス風・ささやき）', pitch: true,
    live: ['source', 'mix', 'octave', 'breath', 'tilt', 'follow'],
    params: { source: 'saw', mix: 1, order: 24, octave: 0, breath: 0, tilt: 0, follow: 1 },
    make(sr, p) { const N = sr > 32000 ? 1024 : 512, ord = p.order | 0; return { sr, N, ord, buf: new Float32Array(N), w: 0, win: Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(TAU * i / (N - 1))), fr: new Float64Array(N), a: new Float64Array(ord + 1), a2: new Float64Array(ord + 1), hist: new Float64Array(ord + 1), g: 0, g2: 0, ph: 0, noise: rng(23), an: new Analyzer(sr, 70, 1100), f0: 200, pre: 0, cnt: 0, dl: new Delay(N), env: 0 }; },
    latency: st => st.N >> 3, // 響きは、いまより半フレームほど前の声から求める(声の大きさの時間の形で合わせた値)
    process(st, p, L, R, n, ctx) {
      const sr = st.sr, N = st.N, ord = st.ord;
      for (let i = 0; i < n; i++) { const x = (L[i] + R[i]) * 0.5; st.buf[st.w] = x - 0.95 * st.pre; st.pre = x; st.w = (st.w + 1) % N; st.an.push(x); st.dl.push(x); }
      // 128 サンプルごとに響き(LPC)を計算し直す
      for (let i = 0; i < N; i++) st.fr[i] = st.buf[(st.w + i) % N] * st.win[i];
      st.a2.set(st.a); st.g2 = st.g; const e = lpcFrame(st.fr, ord, st.a); st.g = Math.sqrt(Math.max(e, 0) / (N * 0.375)); // 窓で小さくなった分を戻す
      let f = ctx.voiced && ctx.f0 > 0 ? ctx.f0 : st.an.voiced ? st.an.f0 : st.f0; f *= Math.pow(2, p.octave); st.f0 += (f - st.f0) * 0.05;
      const voiced = ctx.voiced || st.an.voiced;
      for (let i = 0; i < n; i++) {
        const t = i / n; let ex;
        const nz = st.noise() * 2 - 1;
        if (p.source === 'noise') ex = nz * 1.73; // 雑音・のこぎり波とも、大きさ(RMS) 1 にそろえる
        else { st.ph += st.f0 / sr; if (st.ph >= 1) st.ph -= 1; const dt = st.f0 / sr; let v = 2 * st.ph - 1; if (st.ph < dt) { const q = st.ph / dt; v -= q + q - q * q - 1; } else if (st.ph > 1 - dt) { const q = (st.ph - 1) / dt; v -= q * q + q + q + 1; } ex = voiced ? v * 1.73 * (1 - p.breath * 0.5) + nz * 1.73 * p.breath * 0.5 : nz * 1.2; }
        const g = st.g2 + (st.g - st.g2) * t; let y = ex * g;
        for (let k = 1; k <= ord; k++) y -= (st.a2[k] + (st.a[k] - st.a2[k]) * t) * st.hist[k];
        for (let k = ord; k > 1; k--) st.hist[k] = st.hist[k - 1]; st.hist[1] = clamp(y, -8, 8);
        st.de = y + 0.95 * (st.de || 0); // 分析で高い音を強めた分を戻す
        const o = st.de, d = st.dl.tap(N >> 1); // 元の声は同じだけ遅らせて混ぜる
        const v = d * (1 - p.mix) + o * p.mix; L[i] = v; R[i] = v;
      }
    }
  });

  def('ring', { label: 'リングモジュレーション', live: 'all', params: { freq: 90, track: 0, ratio: 1.5, mix: 0.8, lfo: 0, lfoRate: 0.5 },
    make(sr) { return { sr, ph: 0, ph2: 0 }; },
    process(st, p, L, R, n, ctx) { const sr = st.sr; for (let i = 0; i < n; i++) { st.ph2 += TAU * p.lfoRate / sr; const f = (p.track && ctx.voiced && ctx.f0 > 0 ? ctx.f0 * p.ratio : p.freq) * (1 + p.lfo * Math.sin(st.ph2)); st.ph += TAU * f / sr; if (st.ph > TAU) st.ph -= TAU; const m = Math.sin(st.ph); L[i] = L[i] * (1 - p.mix) + L[i] * m * p.mix * 1.3; R[i] = R[i] * (1 - p.mix) + R[i] * m * p.mix * 1.3; } } });

  def('crush', { label: 'ビットクラッシャー', live: 'all', params: { bits: 6, rate: 8000, mix: 1, jitter: 0 },
    make(sr) { return { sr, c: 0, hl: 0, hr: 0, r: rng(5) }; },
    process(st, p, L, R, n) { const step = st.sr / clamp(p.rate, 500, st.sr), q = Math.pow(2, clamp(p.bits, 1, 16) - 1);
      for (let i = 0; i < n; i++) { st.c += 1; if (st.c >= step * (1 + p.jitter * (st.r() - 0.5))) { st.c -= step; st.hl = Math.round(L[i] * q) / q; st.hr = Math.round(R[i] * q) / q; } L[i] = L[i] * (1 - p.mix) + st.hl * p.mix; R[i] = R[i] * (1 - p.mix) + st.hr * p.mix; } } });

  // テンポに合わせた区切り(拍の 1/4 … 1/32)
  const divSec = (p, ctx) => 60 / (p.bpm > 0 ? p.bpm : ctx.bpm > 0 ? ctx.bpm : 120) * 4 * (p.div || 0.0625);
  def('stutter', { label: 'スタッター（言葉をくり返す）', live: 'all', params: { div: 1 / 16, repeats: 4, bpm: 0, trigger: 'onset', thresh: -36, mix: 1, every: 2 },
    make(sr) { return { sr, buf: new Float32Array(sr * 3), bw: 0, play: -1, len: 0, rep: 0, env: 0, quiet: 1, bar: 0, fade: 0 }; },
    process(st, p, L, R, n, ctx) { const sr = st.sr, th = dbg(p.thresh), seg = Math.max(64, Math.round(divSec(p, ctx) * sr));
      for (let i = 0; i < n; i++) { const x = (L[i] + R[i]) * 0.5; st.env = follow(st.env, x, coef(2, sr), coef(80, sr));
        // 歌い出し(静か → 声)で、最初の区切りを録っておき、くり返す
        st.slow = (st.slow || 0) + (Math.abs(x) - (st.slow || 0)) * coef(120, sr); st.since = (st.since || 0) + 1;
        if (st.play < 0) { const onset = st.env > th && (st.quiet > sr * 0.12 || (st.env > st.slow * 2.2 && st.since > sr * 60 / (p.bpm > 0 ? p.bpm : ctx.bpm > 0 ? ctx.bpm : 120) * p.every)); // 歌い出し、または言葉の頭(急に大きくなった所。前のくり返しから every 拍あける)
          if (onset && !(st.rec > 0)) { st.bw = 0; st.rec = seg; st.since = 0; } if (st.env < th * 0.5) st.quiet++; else st.quiet = 0;
          if (st.rec > 0) { st.buf[st.bw++] = x; if (--st.rec === 0) { st.play = 0; st.len = seg; st.rep = 1; } } }
        if (st.play >= 0) { const k = st.play, a = Math.min(1, k / 32, (st.len - k) / 32), y = st.buf[k] * a; st.play++; if (st.play >= st.len) { st.play = 0; st.rep++; if (st.rep >= p.repeats) { st.play = -1; st.quiet = 0; } }
          L[i] = L[i] * (1 - p.mix) + y * p.mix; R[i] = R[i] * (1 - p.mix) + y * p.mix; } } } });

  def('glitch', { label: 'グリッチ（細かく切ってくり返す）', live: ['div', 'bpm', 'prob', 'reverse', 'repeat', 'drop', 'mix'], params: { div: 1 / 16, bpm: 0, prob: 0.45, reverse: 0.25, repeat: 0.5, drop: 0.15, mix: 1, seed: 3 },
    make(sr, p) { return { sr, buf: new Float32Array(sr * 2), w: 0, pos: 0, mode: 0, seg: 0, r: rng(p.seed | 0), src: 0 }; },
    process(st, p, L, R, n, ctx) { const sr = st.sr, seg = Math.max(64, Math.round(divSec(p, ctx) * sr)), B = st.buf.length;
      for (let i = 0; i < n; i++) { const x = (L[i] + R[i]) * 0.5; st.buf[st.w] = x; st.w = (st.w + 1) % B;
        if (st.pos === 0) { const r = st.r(); st.mode = r < p.prob ? (st.r() < p.reverse ? 2 : st.r() < p.drop ? 3 : 1) : 0; st.src = (st.w - seg + B) % B; st.seg = seg; }
        let y = x; const k = st.pos, a = Math.min(1, k / 48, (st.seg - k) / 48);
        if (st.mode === 1) y = st.buf[(st.src - st.seg + k + B * 2) % B] * a; // 前の区切りをもう一度
        else if (st.mode === 2) y = st.buf[(st.src + st.seg - 1 - k + B * 2) % B] * a; // 逆回し
        else if (st.mode === 3) y = x * (k % 2048 < 1024 ? 1 : 0.0) * a; // ぶつ切り
        st.pos = (st.pos + 1) % st.seg; L[i] = L[i] * (1 - p.mix) + y * p.mix; R[i] = R[i] * (1 - p.mix) + y * p.mix; } } });

  def('eq', { label: 'イコライザー（太さ・明るさ・やわらかさ）', params: { lowcut: 0, highcut: 0, low: 0, lowF: 180, mid: 0, midF: 1000, midQ: 0.9, pres: 0, presF: 3500, air: 0, soft: 0 }, live: 'all',
    make(sr, p) { const st = { sr, f: [] }; for (let k = 0; k < 9; k++) st.f.push([new Biquad('none', 1000, 0.7, 0, sr), new Biquad('none', 1000, 0.7, 0, sr)]); MODS.eq.update(st, p); return st; },
    update(st, p) { const sr = st.sr, d = [[p.lowcut > 0, 'hp', p.lowcut, 0.8, 0], [p.lowcut > 0, 'hp', p.lowcut, 0.8, 0], [p.highcut > 0, 'lp', p.highcut, 0.8, 0], [p.highcut > 0, 'lp', p.highcut, 0.8, 0], [!!p.low, 'ls', p.lowF, 0.7, p.low], [!!p.mid, 'peak', p.midF, p.midQ, p.mid], [!!p.pres, 'peak', p.presF, 0.9, p.pres], [!!p.air, 'hs', 9000, 0.7, p.air], [!!p.soft, 'peak', 4200, 1.2, -p.soft]];
      st.act = []; d.forEach((q, k) => { if (q[0]) { st.f[k][0].set(q[1], q[2], q[3], q[4], sr); st.f[k][1].set(q[1], q[2], q[3], q[4], sr); st.act.push(st.f[k]); } }); }, // 係数だけ変える(フィルターの中の状態はそのまま → つまみを動かしてもプチッと鳴らない)
    process(st, p, L, R, n) { for (const f of st.act) for (let i = 0; i < n; i++) { L[i] = f[0].p(L[i]); R[i] = f[1].p(R[i]); } } });

  def('drive', { label: 'ひずみ（サチュレーション）', live: ['drive', 'mix', 'out', 'mode'], params: { drive: 6, mix: 1, out: 0, mode: 'tanh', tone: 0 },
    make(sr, p) { return { tl: new Biquad('lp', p.tone > 0 ? p.tone : 20000, 0.7, 0, sr), tr: new Biquad('lp', p.tone > 0 ? p.tone : 20000, 0.7, 0, sr) }; },
    process(st, p, L, R, n) { const k = dbg(p.drive), o = dbg(p.out) / Math.tanh(k) ; const sh = x => p.mode === 'fold' ? Math.sin(x * k) : Math.tanh(x * k);
      for (let i = 0; i < n; i++) { let l = sh(L[i]) * o, r = sh(R[i]) * o; if (p.tone > 0) { l = st.tl.p(l); r = st.tr.p(r); } L[i] = L[i] * (1 - p.mix) + l * p.mix; R[i] = R[i] * (1 - p.mix) + r * p.mix; } } });

  def('comp', { label: 'コンプ', live: 'all', params: { thresh: -22, ratio: 4, attack: 6, release: 120, makeup: 0 },
    make(sr) { return { sr, env: 0 }; },
    process(st, p, L, R, n) { const at = coef(p.attack, st.sr), rl = coef(p.release, st.sr), mk = dbg(p.makeup);
      for (let i = 0; i < n; i++) { const a = Math.max(Math.abs(L[i]), Math.abs(R[i])); st.env = a > st.env ? st.env + (a - st.env) * at : st.env + (a - st.env) * rl; const lv = 20 * Math.log10(st.env + 1e-9), over = lv - p.thresh, g = over > 0 ? dbg(-over * (1 - 1 / p.ratio)) * mk : mk; L[i] *= g; R[i] *= g; } } });

  // 雑音(テープ・ラジオ): 声が出ている間だけ鳴らすこともできる
  def('noise', { label: '雑音（サー・プチッ）', live: ['hiss', 'crackle', 'hum', 'gateFollow'], params: { hiss: -42, crackle: 0, hum: 0, gateFollow: 1, color: 5000 },
    make(sr, p) { return { sr, r: rng(31), env: 0, lp: new Biquad('lp', p.color, 0.7, 0, sr), hp: new Biquad('hp', 300, 0.7, 0, sr), ph: 0 }; },
    process(st, p, L, R, n) { const sr = st.sr, h = dbg(p.hiss);
      for (let i = 0; i < n; i++) { st.env = follow(st.env, (L[i] + R[i]) * 0.5, coef(5, sr), coef(250, sr)); const g = p.gateFollow ? clamp(st.env * 20, 0, 1) : 1;
        let z = st.hp.p(st.lp.p(st.r() * 2 - 1)) * h * g; if (p.crackle > 0 && st.r() < p.crackle * 0.0004) z += (st.r() - 0.5) * 0.25 * g; if (p.hum > 0) { st.ph += TAU * 50 / sr; z += Math.sin(st.ph) * p.hum * 0.01 * g; }
        L[i] += z; R[i] += z; } } });

  // テープのゆれ(ワウ・フラッター)
  def('wobble', { label: 'テープのゆれ', live: 'all', params: { wow: 0.6, flutter: 0.15, rate: 0.5 },
    make(sr) { return { sr, dl: new Delay(Math.ceil(sr * 0.05)), dr: new Delay(Math.ceil(sr * 0.05)), a: 0, b: 0, r: rng(9), drift: 0 }; },
    latency: st => Math.round(st.sr * 0.008),
    process(st, p, L, R, n) { const sr = st.sr; for (let i = 0; i < n; i++) { st.a += TAU * p.rate / sr; st.b += TAU * 6.3 / sr; st.drift += (st.r() - 0.5) * 0.002 - st.drift * 0.0005;
        const d = sr * (0.008 + 0.0015 * p.wow * Math.sin(st.a) + 0.0003 * p.flutter * Math.sin(st.b) + 0.0005 * st.drift); st.dl.push(L[i]); st.dr.push(R[i]); L[i] = st.dl.tap(d); R[i] = st.dr.tap(d); } } });

  def('delay', { label: 'ディレイ（やまびこ）', live: ['mode', 'time', 'timeR', 'sync', 'divL', 'divR', 'feedback', 'mix'], params: { mode: 'stereo', time: 0.25, timeR: 0.375, sync: 1, divL: 1 / 8, divR: 1 / 4, feedback: 0.35, mix: 0.3, hp: 300, lp: 6000 },
    make(sr, p) { return { sr, l: new Delay(sr * 2.1), r: new Delay(sr * 2.1), fl: [new Biquad('hp', p.hp, 0.7, 0, sr), new Biquad('lp', p.lp, 0.7, 0, sr)], fr: [new Biquad('hp', p.hp, 0.7, 0, sr), new Biquad('lp', p.lp, 0.7, 0, sr)], yl: 0, yr: 0 }; },
    process(st, p, L, R, n, ctx) { const sr = st.sr, beat = 60 / (ctx.bpm > 0 ? ctx.bpm : 120), tl = clamp(p.sync ? beat * 4 * p.divL : p.time, 0.02, 2) * sr, tr = clamp(p.sync ? beat * 4 * p.divR : p.timeR, 0.02, 2) * sr, fb = clamp(p.feedback, 0, 0.85);
      for (let i = 0; i < n; i++) { const x = (L[i] + R[i]) * 0.5; const dl = st.fl[1].p(st.fl[0].p(st.l.tap(tl))), dr = st.fr[1].p(st.fr[0].p(st.r.tap(p.mode === 'slap' ? tl : tr)));
        if (p.mode === 'pingpong') { st.l.push(x + dr * fb); st.r.push(dl * fb); } else if (p.mode === 'slap') { st.l.push(x + dl * fb * 0.4); st.r.push(x + dr * fb * 0.4); } else { st.l.push(x + dl * fb); st.r.push(x + dr * fb); }
        L[i] += dl * p.mix * 1.2; R[i] += dr * p.mix * 1.2; } } });

  // 残響(8 本の遅延線のフィードバック網)
  def('reverb', { label: 'リバーブ（残響）', live: ['pre', 'mix', 'width', 'mod'], params: { size: 0.7, decay: 2.2, damp: 5500, pre: 20, mix: 0.25, width: 1, mod: 0.3 },
    make(sr, p) { const L0 = [1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116], sc = sr / 44100 * (0.5 + p.size); const st = { sr, d: L0.map(l => new Delay(Math.ceil(l * sc * 1.1) + 64)), len: L0.map(l => l * sc), lp: L0.map(() => new Biquad('lp', p.damp, 0.6, 0, sr)), pre: new Delay(Math.ceil(sr * 0.25)), ph: 0, v: new Float32Array(8) }; st.g = st.len.map(l => Math.pow(10, -3 * l / sr / Math.max(0.2, p.decay))); return st; },
    process(st, p, L, R, n) { const sr = st.sr, v = st.v; for (let i = 0; i < n; i++) { const x = (L[i] + R[i]) * 0.5; st.pre.push(x); const xin = st.pre.tap(p.pre * sr / 1000); st.ph += TAU * 0.7 / sr;
        let s = 0; for (let k = 0; k < 8; k++) { v[k] = st.lp[k].p(st.d[k].tap(st.len[k] + (k < 2 ? p.mod * 6 * Math.sin(st.ph + k) : 0))) * st.g[k]; s += v[k]; } s *= 0.25;
        for (let k = 0; k < 8; k++) st.d[k].push(xin * 0.35 + v[k] - s);
        const ol = v[0] + v[2] + v[4] + v[6], or = v[1] + v[3] + v[5] + v[7], w = p.width, a = (ol + or) * 0.5, b = (ol - or) * 0.5 * w;
        L[i] += (a + b) * p.mix * 0.9; R[i] += (a - b) * p.mix * 0.9; } } });

  // 左右の広がり
  def('width', { label: '左右の広がり', live: 'all', params: { width: 1.4, haas: 0 },
    make(sr) { return { sr, d: new Delay(Math.ceil(sr * 0.03)) }; },
    process(st, p, L, R, n) { for (let i = 0; i < n; i++) { let l = L[i], r = R[i]; if (p.haas > 0) { st.d.push(r); r = st.d.tap(p.haas * st.sr / 1000); } const m = (l + r) * 0.5, s = (l - r) * 0.5 * p.width; L[i] = m + s; R[i] = m - s; } } });


  // ---------- 42 のプリセット ----------
  // kind: 'timbre' = 声質を近づける信号処理(別人の声への変換ではない) / 'effect' = 意図して音を変える加工 / 'layer' = 声を重ねる
  const T = (o) => ({ type: 'tune', p: o }), E = (o) => ({ type: 'eq', p: o }), C = (o) => ({ type: 'comp', p: o || {} }), F = (type, o, wet) => ({ type, p: o || {}, wet });
  const PRESETS = [
    // ナチュラル(声質に近づける・DSP)
    { id: 'natFemale', no: 1, cat: 'natural', name: 'Natural Female', ja: 'ナチュラル女性', kind: 'timbre', desc: '声の響きを少し細く、明るくします。歌の高さはそのままです。機械っぽく聞こえたら、変換強度を下げてみてください。', fx: [T({ mode: 'shift', formant: 3 }), E({ low: -2, lowF: 200, pres: 1.5, air: 2 })] },
    { id: 'softFemale', no: 2, cat: 'natural', name: 'Soft Female', ja: 'やわらか女性', kind: 'timbre', desc: '細めの声質に、耳に痛い帯域をおさえて、やわらかく落ち着いた声に。', fx: [T({ mode: 'shift', formant: 2.5 }), E({ low: -1.5, soft: 3.5, air: 1 }), C({ thresh: -26, ratio: 2.5, attack: 12, release: 160 })] },
    { id: 'cute', no: 3, cat: 'natural', name: 'Cute Voice', ja: 'かわいい声', kind: 'timbre', desc: '声の響きを小さく・明るくして、かわいらしい声質に。', fx: [T({ mode: 'shift', formant: 4.2 }), E({ low: -3, lowF: 220, pres: 3, presF: 3000, air: 3 })] },
    { id: 'anime', no: 4, cat: 'natural', name: 'Anime Voice', ja: 'アニメ声', kind: 'timbre', desc: 'さらに細く、鼻にかかった明るさ(1.5kHz)と抜けを強めた、アニメ的な声質の表現。', fx: [T({ mode: 'shift', formant: 5.2 }), E({ low: -3.5, mid: 2.5, midF: 1500, midQ: 1.2, pres: 4, air: 2 }), C({ thresh: -24, ratio: 3 })] },
    { id: 'andro', no: 5, cat: 'natural', name: 'Androgynous', ja: '中性的な声', kind: 'timbre', desc: '男女どちらとも取れる、中くらいの声質に少しだけ寄せて、やわらかく。', fx: [T({ mode: 'shift', formant: 1.5 }), E({ low: -1, soft: 2, air: 1.5 })] },
    { id: 'deepMale', no: 6, cat: 'natural', name: 'Deep Male', ja: '低く太い男性', kind: 'timbre', desc: '声の響きを大きく(太く)して、胸の響きを足した低く太い声質に。高さは変えません。', fx: [T({ mode: 'shift', formant: -3 }), E({ low: 3, lowF: 150, pres: -1, air: -2 })] },
    { id: 'cool', no: 7, cat: 'natural', name: 'Cool Voice', ja: 'クールな声', kind: 'timbre', desc: '少し太く、こもりを取って、言葉の輪郭(3kHz)をはっきりさせた落ち着いた声。', fx: [T({ mode: 'shift', formant: -1 }), E({ lowcut: 90, mid: -1.5, midF: 350, pres: 2.5, presF: 3000 }), C({ thresh: -24, ratio: 3, attack: 8 })] },
    { id: 'husky', no: 8, cat: 'natural', name: 'Husky Enhance', ja: 'ハスキーを整える', kind: 'timbre', desc: 'かすれ・ザラつきはそのまま（音程の加工はしません）。箱鳴り(500Hz)を減らし、強弱をそろえて聞きやすく。', fx: [E({ lowcut: 100, mid: -1.5, midF: 500, pres: 1, soft: 1.5, air: 1.5 }), C({ thresh: -24, ratio: 2.5, attack: 15, release: 150 })] },
    // テクノ・電子音
    { id: 'hardTune', no: 9, cat: 'techno', name: 'Hard Tune', ja: 'ハードチューン（ケロケロ）', kind: 'effect', desc: '音階へ一瞬で合わせる、カクカクした電子的な音程（ケロケロボイス）。キー・スケール・合わせる速さを変えられます。', fx: [T({ mode: 'snap', amount: 1, speed: 0, humanize: 0, vibrato: 0 }), E({ pres: 2, air: 1.5 }), C({ thresh: -22, ratio: 3 })] },
    { id: 'softTune', no: 10, cat: 'techno', name: 'Soft Tune', ja: 'ソフトチューン', kind: 'effect', desc: '自然さを残した軽い電子的な音程補正。ビブラートやのばした音の揺れは残します。', fx: [T({ mode: 'snap', amount: 0.8, speed: 60, humanize: 0.4, vibrato: 0.85 })] },
    { id: 'keyLock', no: 11, cat: 'techno', name: 'Key Lock', ja: 'キーロック', kind: 'effect', desc: '指定したキー・スケールの音へ寄せます（自動のときは、カラオケから調べたキー）。', fx: [T({ mode: 'snap', amount: 1, speed: 25, humanize: 0.2, vibrato: 0.6 })] },
    { id: 'vocoder', no: 12, cat: 'techno', name: 'Synth Vocoder', ja: 'シンセボコーダー', kind: 'effect', desc: '声を 20 の帯域に分けて、その大きさでシンセ（3 本ずらしたのこぎり波）を鳴らす本物のボコーダー。シンセの高さは歌っている音を音階に合わせたもの。', fx: [F('vocoder', { bands: 20, carrier: 'super', clarity: 0.35 }), E({ lowcut: 80, pres: 2 }), F('ensemble', { voices: 2, gain: 0.35, delay: 18 })] },
    { id: 'robot', no: 13, cat: 'techno', name: 'Robot Voice', ja: 'ロボット', kind: 'effect', desc: '音程の揺れを止めて一本調子にし、低い変調と固い音色で機械の声に。', fx: [T({ mode: 'flat', amount: 1, formant: -1 }), F('ring', { freq: 45, mix: 0.3 }), E({ lowcut: 140, mid: 3, midF: 1200, pres: 2 }), F('drive', { drive: 4, mix: 0.5 })] },
    { id: 'fmtRobot', no: 14, cat: 'techno', name: 'Formant Robot', ja: 'フォルマントロボット', kind: 'effect', desc: '一本調子にして、声の響きを大きくずらし、高さに合わせた変調を重ねた特殊なロボット声。', fx: [T({ mode: 'flat', amount: 1, formant: -5.5 }), F('ring', { track: 1, ratio: 2, mix: 0.35 }), E({ lowcut: 120, pres: 3 })] },
    { id: 'talkbox', no: 15, cat: 'techno', name: 'Talkbox Style', ja: 'トークボックス風', kind: 'effect', desc: '声の響き(LPC)を取り出して、のこぎり波のシンセをその響きで鳴らすデジタルのまねです（本物のトークボックスとは別物）。', fx: [T({ mode: 'snap', amount: 1, speed: 10 }), F('lpc', { source: 'saw', mix: 1 }), E({ mid: 3, midF: 1000, lowcut: 90 }), F('drive', { drive: 3, mix: 0.4 })] },
    { id: 'electroPop', no: 16, cat: 'techno', name: 'Electro Pop', ja: 'エレクトロポップ', kind: 'effect', desc: '強めの音程補正 + 少し細い声質 + 左右のダブル + うっすらディレイ。', fx: [T({ mode: 'snap', amount: 1, speed: 12, formant: 1 }), E({ pres: 2.5, air: 2.5, lowcut: 100 }), C({ thresh: -22, ratio: 4 }), F('ensemble', { voices: 2, gain: 0.45, delay: 20, detune: 6 }), F('delay', { mode: 'stereo', mix: 0.14, feedback: 0.25 })] },
    { id: 'bitcrush', no: 17, cat: 'techno', name: 'Bitcrusher', ja: 'ビットクラッシャー', kind: 'effect', desc: 'サンプリング周波数(8kHz)と量子化(6bit)を下げて、デジタルな粗さを出します。', fx: [F('crush', { bits: 6, rate: 8000, mix: 0.8 }), E({ highcut: 9000 })] },
    { id: 'glitch', no: 18, cat: 'techno', name: 'Glitch Voice', ja: 'グリッチ', kind: 'effect', desc: '声を 16 分音符ずつに切って、ところどころくり返し・逆回し・ぶつ切りにします（テンポに合わせる）。', fx: [F('glitch', { div: 1 / 16, prob: 0.45 })] },
    { id: 'stutter', no: 19, cat: 'techno', name: 'Stutter Voice', ja: 'スタッター', kind: 'effect', desc: '歌い出しの言葉を、テンポに合わせて（1/4〜1/32）くり返します。', fx: [F('stutter', { div: 1 / 16, repeats: 4 })] },
    { id: 'ringMod', no: 20, cat: 'techno', name: 'Ring Modulation', ja: 'リングモジュレーション', kind: 'effect', desc: '声に別の周波数(110Hz)を掛け合わせて、金属的な電子音に。周波数・Dry/Wet を変えられます。', fx: [F('ring', { freq: 110, mix: 0.7 })] },
    // ハモリ・多重
    { id: 'upHarm', no: 21, cat: 'harmony', name: 'Upper Harmony', ja: '上ハモ', kind: 'layer', desc: '歌っている音から、キー・スケールの中で 3 度上（音階で 2 つ上）の声を重ねます。', fx: [F('harm', { voices: [{ steps: 2, semi: 0, pan: -0.35, gain: 0.6 }] })] },
    { id: 'lowHarm', no: 22, cat: 'harmony', name: 'Lower Harmony', ja: '下ハモ', kind: 'layer', desc: 'キー・スケールの中で 3 度下（音階で 2 つ下）の声を重ねます。', fx: [F('harm', { voices: [{ steps: -2, semi: 0, pan: 0.35, gain: 0.6 }] })] },
    { id: 'fifthHarm', no: 23, cat: 'harmony', name: 'Fifth Harmony', ja: '5度ハモ', kind: 'layer', desc: 'キー・スケールの中で 5 度上（音階で 4 つ上）の声を重ねます。', fx: [F('harm', { voices: [{ steps: 4, semi: 0, pan: -0.3, gain: 0.5 }] })] },
    { id: 'octUp', no: 24, cat: 'harmony', name: 'Octave Up', ja: 'オクターブ上', kind: 'layer', desc: '1 オクターブ上の声を、声の太さを保って重ねます。', fx: [F('harm', { voices: [{ steps: 0, semi: 12, pan: 0, gain: 0.55 }] })] },
    { id: 'octDown', no: 25, cat: 'harmony', name: 'Octave Down', ja: 'オクターブ下', kind: 'layer', desc: '1 オクターブ下の声を、声の太さを保って重ねます。', fx: [F('harm', { voices: [{ steps: 0, semi: -12, pan: 0, gain: 0.6 }] }), E({ lowcut: 60 })] },
    { id: 'double', no: 26, cat: 'harmony', name: 'Vocal Double', ja: 'ダブル', kind: 'layer', desc: '24ms ずらしてゆっくり揺らした同じ声を重ねる自然なダブル（くし形の音の欠けが出ない間隔）。', fx: [F('ensemble', { voices: 1, delay: 24, depth: 2.5, detune: 10, width: 0.8, gain: 0.55 })] },
    { id: 'choir', no: 27, cat: 'harmony', name: 'Choir', ja: 'クワイア', kind: 'layer', desc: '6 人ぶんの少しずつずれた声を左右に並べ、うっすら響きを足した合唱。', fx: [F('ensemble', { voices: 6, delay: 26, spread: 18, depth: 4, gain: 0.6, rate: 0.25 }), F('reverb', { size: 0.8, decay: 2.4, mix: 0.18 })] },
    { id: 'unison', no: 28, cat: 'harmony', name: 'Wide Unison', ja: 'ワイドユニゾン', kind: 'layer', desc: '同じ高さの声を 4 つ重ねて、左右いっぱいに広げます。', fx: [F('ensemble', { voices: 4, delay: 20, spread: 12, depth: 2.5, width: 1, gain: 0.55 }), F('width', { width: 1.5 })] },
    // キャラクター
    { id: 'whisper', no: 29, cat: 'character', name: 'Whisper', ja: 'ささやき', kind: 'effect', desc: '声の響き(LPC)はそのままに、声帯の音を息の音に置きかえたささやき声。', fx: [F('lpc', { source: 'noise', mix: 1 }), E({ lowcut: 160, air: 2 })] },
    { id: 'airy', no: 30, cat: 'character', name: 'Airy', ja: 'エアリー', kind: 'timbre', desc: '息の成分を混ぜて、高い帯域の空気感を足したやわらかい声。', fx: [F('lpc', { source: 'noise', mix: 0.3 }), E({ air: 4, soft: 2 })] },
    { id: 'power', no: 31, cat: 'character', name: 'Power Voice', ja: 'パワーボイス', kind: 'timbre', desc: '強めのコンプと軽いひずみ、胸の響きと抜けを足して、前に出る力強い声に。', fx: [E({ low: 2, lowF: 180, mid: 1.5, midF: 900, pres: 3 }), C({ thresh: -28, ratio: 5, attack: 4, release: 90, makeup: 3 }), F('drive', { drive: 3, mix: 0.35 }), F('ensemble', { voices: 2, gain: 0.22, delay: 16 })] },
    { id: 'dream', no: 32, cat: 'character', name: 'Dream Voice', ja: 'ドリーム', kind: 'effect', desc: '少し細くやわらかい声を重ね、長い響きと左右のやまびこで幻想的に。', fx: [T({ mode: 'shift', formant: 1 }), E({ soft: 3, air: 2 }), F('ensemble', { voices: 3, gain: 0.4 }), F('delay', { mode: 'pingpong', mix: 0.16, feedback: 0.4 }), F('reverb', { size: 1, decay: 4.2, mix: 0.35, mod: 0.6 })] },
    { id: 'child', no: 33, cat: 'character', name: 'Childlike', ja: '子どもっぽい声', kind: 'timbre', desc: '声の響きをかなり小さくして、軽く高い声質に近づけます（高さを上げたいときは「高さ」で）。', fx: [T({ mode: 'shift', formant: 6.5 }), E({ low: -4, lowF: 250, pres: 2 })] },
    { id: 'monster', no: 34, cat: 'character', name: 'Monster', ja: 'モンスター', kind: 'effect', desc: '1 オクターブ下・響きを大きくして、ひずみを足した、低く重い非現実的な声。', fx: [T({ mode: 'shift', shift: -12, formant: -6 }), F('drive', { drive: 8, mix: 0.6 }), E({ low: 4, lowF: 120, air: -3 })] },
    { id: 'alien', no: 35, cat: 'character', name: 'Alien', ja: 'エイリアン', kind: 'effect', desc: '響きを細くし、高さに合わせてゆれる変調と短いやまびこで SF 風に。', fx: [T({ mode: 'shift', formant: 3.5 }), F('ring', { track: 1, ratio: 1.5, mix: 0.5, lfo: 0.3, lfoRate: 0.7 }), F('delay', { mode: 'slap', sync: 0, time: 0.06, mix: 0.25, feedback: 0.5 })] },
    { id: 'dark', no: 36, cat: 'character', name: 'Dark Voice', ja: 'ダーク', kind: 'effect', desc: '少し太く、高い帯域をおとし、暗い響きと軽いひずみで重い雰囲気に。', fx: [T({ mode: 'shift', formant: -2.5 }), E({ low: 2, pres: -2, air: -4 }), F('drive', { drive: 2, mix: 0.3 }), F('reverb', { size: 0.8, decay: 2.8, damp: 2500, mix: 0.22 })] },
    // レトロ・ローファイ
    { id: 'tel', no: 37, cat: 'lofi', name: 'Telephone', ja: '電話', kind: 'effect', desc: '電話の帯域(400Hz〜3.2kHz)にせばめ、少しひずませます。', fx: [E({ lowcut: 400, highcut: 3200, mid: 6, midF: 1700, midQ: 1.2 }), F('drive', { drive: 6, mix: 0.7 }), F('crush', { bits: 12, rate: 8000, mix: 0.6 })] },
    { id: 'mega', no: 38, cat: 'lofi', name: 'Megaphone', ja: 'メガホン', kind: 'effect', desc: '中域(2kHz)だけが強く、割れ気味に鳴る拡声器の音。', fx: [E({ lowcut: 650, highcut: 4200, mid: 9, midF: 2000, midQ: 1.5 }), F('drive', { drive: 14, mix: 1, tone: 4500 }), F('delay', { mode: 'slap', sync: 0, time: 0.09, mix: 0.12, feedback: 0.2 })] },
    { id: 'radio', no: 39, cat: 'lofi', name: 'Radio', ja: 'ラジオ', kind: 'effect', desc: 'AM ラジオの帯域・ひずみに、声に合わせた「サー」と、ときどきの「プチッ」、電波のゆれ。', fx: [E({ lowcut: 260, highcut: 4200, mid: 4, midF: 1300 }), F('drive', { drive: 4, mix: 0.6 }), F('wobble', { wow: 0.25, flutter: 0, rate: 0.23 }), F('noise', { hiss: -50, crackle: 0.6, gateFollow: 1, color: 4000 })] },
    { id: 'walkie', no: 40, cat: 'lofi', name: 'Walkie Talkie', ja: 'トランシーバー', kind: 'effect', desc: '無線機の狭い帯域と強いひずみ、話している間だけ鳴る雑音。', fx: [E({ lowcut: 420, highcut: 2600, mid: 6, midF: 1500, midQ: 1.3 }), F('drive', { drive: 11, mix: 1, tone: 3200 }), F('noise', { hiss: -40, gateFollow: 1, color: 3000 })] },
    { id: 'tape', no: 41, cat: 'lofi', name: 'Vintage Tape', ja: 'ヴィンテージテープ', kind: 'effect', desc: 'テープのゆれ(ワウ・フラッター)、やわらかいひずみ、高域のおちた音とヒスノイズ。', fx: [F('wobble', { wow: 0.7, flutter: 0.35, rate: 0.5 }), F('drive', { drive: 4, mix: 0.6, tone: 9000 }), E({ highcut: 9500, low: 1.5, lowF: 120 }), F('noise', { hiss: -56, gateFollow: 0, color: 7000 })] },
    { id: 'lofiDigital', no: 42, cat: 'lofi', name: 'Lo-Fi Digital', ja: 'ローファイデジタル', kind: 'effect', desc: '8bit・11kHz に、ゆらぐクロックと、ときどき起きるデジタルの音飛び。', fx: [F('crush', { bits: 8, rate: 11025, jitter: 0.15, mix: 1 }), E({ highcut: 6000, lowcut: 120 }), F('glitch', { div: 1 / 32, prob: 0.08, reverse: 0, drop: 0.5 })] },
  ];
  const CATS = [['natural', 'ナチュラル'], ['techno', 'テクノ・電子音'], ['harmony', 'ハモリ・コーラス'], ['character', 'キャラクター'], ['lofi', 'ローファイ']];
  // 並べる順(組み合わせたとき): 音程 → ハモリ → 響き(LPC/ボコーダー) → 変調・ひずみ → EQ → コンプ → 重ね → 切り刻み → ゆれ → 雑音 → やまびこ → 残響 → 広がり
  const ORDER = ['tune', 'harm', 'lpc', 'vocoder', 'ring', 'crush', 'drive', 'eq', 'comp', 'ensemble', 'stutter', 'glitch', 'wobble', 'noise', 'delay', 'reverb', 'width'];
  const STACK = { eq: 1, harm: 1 }; // 重ねてもよいもの(EQ は別の帯域、ハモリは別の声)。ほかは 1 つにまとめる(同じ処理を二重にかけない)
  function presetSpec(id) { const p = PRESETS.find(x => x.id === id); return p ? { fx: JSON.parse(JSON.stringify(p.fx)) } : { fx: [] }; }
  // 2 つの設定を組み合わせる: 同じ種類のエフェクトは 1 つにまとめ(後から足した方の、初期値と違う値を使う)、決まった順に並べる
  function combine(a, b) {
    const out = JSON.parse(JSON.stringify(a.fx || []));
    for (const f of (b.fx || [])) {
      const same = !STACK[f.type] && out.find(x => x.type === f.type);
      if (same) { for (const k in f.p) { if (f.type === 'tune' && (k === 'formant' || k === 'shift')) same.p[k] = (same.p[k] || 0) + f.p[k]; else if (f.type === 'tune' && k === 'mode' && f.p[k] === 'shift') continue; else same.p[k] = f.p[k]; } } // 後から足した方で、書いてある値を使う(音程の「補正なし」は、補正ありを消さない。太さ・高さは足し算)
      else out.push(JSON.parse(JSON.stringify(f)));
    }
    out.sort((x, y) => ORDER.indexOf(x.type) - ORDER.indexOf(y.type));
    return { fx: out };
  }

  // ---------- チェーン(エフェクトを順につなぐ) ----------
  class Slot { // 1 つのエフェクト + Dry/Wet(遅れをそろえて混ぜる) + オン/オフ(切りかえはなめらかに)
    constructor(sr, spec) {
      this.type = spec.type; this.def = MODS[spec.type]; this.on = spec.on !== false; this.wet = spec.wet == null ? 1 : spec.wet;
      this.p = Object.assign({}, JSON.parse(JSON.stringify(this.def.params)), spec.p || {}); this.sr = sr;
      this.st = this.def.make(sr, this.p); this.lat = this.def.latency ? this.def.latency(this.st) : 0;
      this.dL = new Delay(this.lat + 4); this.dR = new Delay(this.lat + 4); this.g = this.on ? 1 : 0; this.wL = new Float32Array(128); this.wR = new Float32Array(128);
    }
    // 設定だけ変える(作り直さない)。作り直しが要る値が変わったときは false
    update(spec) {
      const np = Object.assign({}, JSON.parse(JSON.stringify(this.def.params)), spec.p || {}), lv = this.def.live;
      for (const k in np) if (JSON.stringify(np[k]) !== JSON.stringify(this.p[k]) && !(lv === 'all' || (lv && lv.indexOf(k) >= 0))) return false;
      if (this.type === 'tune' && this.def.latency) { const f = Math.pow(2, (np.formant || 0) / 12) * (np.fmtFollow ? Math.pow(2, (np.shift || 0) / 12 * np.fmtFollow) : 1); if (Math.ceil(this.st.an.Tmax * (1.7 + 1 / Math.min(1, clamp(f, 0.5, 2)))) + 128 > this.lat) return false; } // 声を太くしすぎて遅れが足りなくなるときは作り直す
      if (this.type === 'harm' && (np.voices || []).length !== (this.p.voices || []).length) return false;
      this.p = np; if (this.def.update) this.def.update(this.st, np); this.on = spec.on !== false; this.wet = spec.wet == null ? 1 : spec.wet; return true;
    }
    process(L, R, n, ctx) {
      const tg = this.on ? this.wet : 0;
      if (this.g < 1e-4 && tg === 0) { if (this.lat) for (let i = 0; i < n; i++) { this.dL.push(L[i]); this.dR.push(R[i]); L[i] = this.dL.tap(this.lat); R[i] = this.dR.tap(this.lat); } return; } // 止めているエフェクトは計算しない(遅れだけ合わせる)
      const wL = this.wL, wR = this.wR; wL.set(L.subarray(0, n)); wR.set(R.subarray(0, n));
      this.def.process(this.st, this.p, wL, wR, n, ctx);
      const g0 = this.g, g1 = g0 + (tg - g0) * 0.35; this.g = Math.abs(g1 - tg) < 1e-4 ? tg : g1;
      for (let i = 0; i < n; i++) { const g = g0 + (g1 - g0) * i / n; let dl = L[i], dr = R[i]; if (this.lat) { this.dL.push(L[i]); this.dR.push(R[i]); dl = this.dL.tap(this.lat); dr = this.dR.tap(this.lat); } L[i] = dl * (1 - g) + wL[i] * g; R[i] = dr * (1 - g) + wR[i] * g; }
    }
  }
  class Chain {
    constructor(sr, spec) { this.sr = sr; this.slots = (spec.fx || []).filter(f => MODS[f.type]).map(f => new Slot(sr, f)); this.gain = dbg(spec.out || 0); this.latency = this.slots.reduce((a, s) => a + s.lat, 0); }
    process(L, R, n, ctx) { for (const s of this.slots) s.process(L, R, n, ctx); if (this.gain !== 1) for (let i = 0; i < n; i++) { L[i] *= this.gain; R[i] *= this.gain; } }
  }
  // エンジン: チェーンの切りかえ(30ms でなめらかに)・全体の Dry/Wet・出力の音量・音割れ防止
  class Engine {
    constructor(sr, spec) { this.sr = sr; this.ctx = { key: null, scale: null, bpm: 120, f0: 0, voiced: false }; this.cur = new Chain(sr, spec || {}); this.old = null; this.fade = 0; this.mix = spec && spec.mix != null ? spec.mix : 1; this.out = 1; this.lim = 1;
      this.L = new Float32Array(128); this.R = new Float32Array(128); this.L2 = new Float32Array(128); this.R2 = new Float32Array(128); this.dD = new Delay(sr); this.peakIn = 0; this.peakOut = 0; this.clips = 0; this.dcl = 0; this.dcr = 0; this.dxl = 0; this.dxr = 0; this.autoLv = !spec || spec.autoLevel !== false; this.ei = 0; this.eo = 0; this.lg = 1; }
    // 同じ並びなら、その場で設定だけ変える(音が途切れない)。並びや作り直しが要る値が変わったら、30ms でなめらかに切りかえる
    update(spec) { spec = spec || {}; const fx = (spec.fx || []).filter(f => MODS[f.type]), sl = this.cur.slots;
      if (!this.old && fx.length === sl.length && fx.every((f, k) => f.type === sl[k].type) && fx.every((f, k) => sl[k].update(f))) { this.cur.gain = dbg(spec.out || 0); if (spec.mix != null) this.mix = spec.mix; return 'live'; }
      this.set(spec); return 'rebuild'; }
    set(spec) { this.old = this.cur; this.cur = new Chain(this.sr, spec || {}); this.fade = Math.round(this.sr * 0.03); this.fadeN = this.fade; if (spec && spec.mix != null) this.mix = spec.mix; }
    latency() { return this.cur.latency; }
    // x: モノラルの入力(n ≤ 128)、oL/oR: 出力
    process(x, oL, oR, n) {
      const ctx = this.ctx; let pk = 0; for (let i = 0; i < n; i++) { const a = Math.abs(x[i]); if (a > pk) pk = a; } this.peakIn = Math.max(this.peakIn * 0.9, pk);
      const L = this.L, R = this.R; L.set(x.subarray(0, n)); R.set(x.subarray(0, n)); ctx.f0 = 0; ctx.voiced = false; this.cur.process(L, R, n, ctx);
      if (this.old) { const L2 = this.L2, R2 = this.R2; L2.set(x.subarray(0, n)); R2.set(x.subarray(0, n)); const c2 = Object.assign({}, ctx); this.old.process(L2, R2, n, c2);
        for (let i = 0; i < n; i++) { const a = Math.max(0, this.fade - i) / this.fadeN; L[i] = L[i] * (1 - a) + L2[i] * a; R[i] = R[i] * (1 - a) + R2[i] * a; } this.fade -= n; if (this.fade <= 0) this.old = null; }
      const lat = this.cur.latency;
      // 音量合わせ: 加工した音を、元の声と同じくらいの大きさに(ゆっくり・±12dB まで)。プリセットの聴きくらべで、大きい方が良く聞こえるのを防ぐ
      if (this.autoLv) { let si = 0, so = 0; for (let i = 0; i < n; i++) { si += x[i] * x[i]; so += (L[i] * L[i] + R[i] * R[i]) * 0.5; } const a = 1 - Math.exp(-n / (this.sr * 1.5)); this.ei += (si / n - this.ei) * a; this.eo += (so / n - this.eo) * a;
        if (this.ei > 1e-7 && this.eo > 1e-9) { const want = clamp(Math.sqrt(this.ei / this.eo), 0.25, 4); this.lg += (want - this.lg) * Math.min(1, a * 2); } }
      const lg0 = this.lgPrev == null ? this.lg : this.lgPrev; this.lgPrev = this.lg;
      for (let i = 0; i < n; i++) { this.dD.push(x[i]); const d = this.dD.tap(lat), m = this.mix, gg = this.autoLv ? lg0 + (this.lg - lg0) * i / n : 1; let l = d * (1 - m) + L[i] * m * gg, r = d * (1 - m) + R[i] * m * gg;
        // 直流を取る → 音量 → 音割れ防止(-1dBFS をこえないように、ゆるやかに下げる)
        this.dcl = l - this.dxl + 0.9995 * this.dcl; this.dxl = l; this.dcr = r - this.dxr + 0.9995 * this.dcr; this.dxr = r; l = this.dcl * this.out; r = this.dcr * this.out;
        const a = Math.max(Math.abs(l), Math.abs(r)), want = a * this.lim > 0.89 ? 0.89 / a : 1; this.lim = want < this.lim ? want : this.lim + (1 - this.lim) * 0.0005; if (want < 0.6) this.clips++;
        l *= this.lim; r *= this.lim; l = l > 0.99 ? 0.99 : l < -0.99 ? -0.99 : l; r = r > 0.99 ? 0.99 : r < -0.99 ? -0.99 : r;
        oL[i] = l; oR[i] = r; const o = Math.max(Math.abs(l), Math.abs(r)); if (o > this.peakOut) this.peakOut = o; }
    }
  }
  // 録音した声(モノラル)全体にかける: リアルタイムと同じ 128 サンプルずつ。regions があれば、その範囲だけ別のチェーン(30ms でつなぐ)
  function processBuffer(x, sr, spec, opt) {
    opt = opt || {}; const n = x.length, outL = new Float32Array(n), outR = new Float32Array(n);
    const runOne = sp => { const e = new Engine(sr, sp); Object.assign(e.ctx, opt.ctx || {}); e.out = opt.out || 1; const lat = e.latency(), L = new Float32Array(n), R = new Float32Array(n), bl = new Float32Array(128), bL = new Float32Array(128), bR = new Float32Array(128);
      for (let i = 0; i < n + lat; i += 128) { const m = 128; bl.fill(0); for (let k = 0; k < m && i + k < n; k++) bl[k] = x[i + k]; e.process(bl, bL, bR, m); for (let k = 0; k < m; k++) { const j = i + k - lat; if (j >= 0 && j < n) { L[j] = bL[k]; R[j] = bR[k]; } } if (opt.onProg && (i & 0xffff) === 0) opt.onProg(i / (n + lat)); }
      return [L, R]; }; // 遅れ(latency)は取りのぞいて、元の声と同じ位置にそろえる
    const base = spec && (spec.fx || []).length ? runOne(spec) : [Float32Array.from(x), Float32Array.from(x)];
    outL.set(base[0]); outR.set(base[1]);
    const regs = (opt.regions || []).filter(r => r.b > r.a);
    regs.forEach(rg => { const a0 = Math.max(0, Math.floor((rg.a - 0.5) * sr)), b0 = Math.min(n, Math.ceil((rg.b + 1.5) * sr)); if (b0 <= a0) return; // 範囲の少し前から処理して、響きや遅れの出だしを整える
      const seg = x.subarray(a0, b0), sp = rg.spec && (rg.spec.fx || []).length ? rg.spec : null, r = sp ? (opt.regionRun || ((s, sp2) => { const sv = processBuffer(s, sr, sp2, { ctx: opt.ctx, out: opt.out }); return [sv.L, sv.R]; }))(seg, sp) : [seg, seg];
      const A = Math.round(rg.a * sr), B = Math.round(rg.b * sr), F = Math.round(sr * 0.03);
      for (let j = a0; j < b0; j++) { const k = j - a0, w = j < A - F ? 0 : j < A ? (j - (A - F)) / F : j < B ? 1 : j < B + F ? 1 - (j - B) / F : 0; if (w <= 0) continue; const c = Math.sin(w * Math.PI / 2), d = Math.cos(w * Math.PI / 2); outL[j] = outL[j] * d + r[0][k] * c; outR[j] = outR[j] * d + r[1][k] * c; } });
    return { L: outL, R: outR };
  }
  // 処理の重さ: 1 秒ぶんの声に似た音を処理した時間 ÷ 1 秒(この関数を動かす環境で実測)
  function benchmark(spec, sr, sec) {
    sr = sr || 48000; sec = sec || 1; const e = new Engine(sr, spec), n = Math.round(sr * sec), x = new Float32Array(128), L = new Float32Array(128), R = new Float32Array(128); let ph = 0; const r = rng(3);
    const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()); const t0 = now();
    for (let i = 0; i < n; i += 128) { for (let k = 0; k < 128; k++) { ph += 180 / sr; const s = (ph % 1) * 2 - 1; x[k] = 0.2 * s + 0.01 * (r() - 0.5); } e.process(x, L, R, 128); }
    return (now() - t0) / 1000 / sec;
  }
  root.VFXC = { SCALES, NOTE, MODS, PRESETS, CATS, ORDER, presetSpec, combine, Engine, Chain, processBuffer, benchmark, scaleSet, snapMidi, scaleStep, midiOf, hzOf, Analyzer, learnTone };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.VFXC;
})(typeof globalThis !== 'undefined' ? globalThis : this);
