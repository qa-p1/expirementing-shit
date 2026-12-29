/* Mini Pini OCR in the browser: finds the lines, reads them, checks the dictionary, rebuilds tables. Nothing is sent anywhere. */
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: new URL('ort-wasm-simd-threaded.wasm', location.href).href, mjs: new URL('ort-wasm-simd-threaded.mjs', location.href).href };

const say = (type, data) => postMessage({ type, ...data });
const store = {};
const PARTNER = { best: 'fast' }; // Fast reads everything first; what it is not sure about goes to the bigger reader, and where they differ all judge every proposal
const BIG = {}, THIRD = {}, file = m => BIG[m] || m, team = m => [file(m), PARTNER[m], THIRD[m]].filter(Boolean); // room for a third reader that sees the line stretched 1.5 times; tried, and not better than two
let chars, words;

async function bytes(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('Could not load ' + label);
  const rd = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); n += value.length;
    say('progress', { label, bytes: n });
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function session(name, keep = [name]) {
  if (!store[name]) {
    if (name !== 'det') for (const k of Object.keys(store)) if (k !== 'det' && !keep.includes(k)) { await store[k].release?.(); delete store[k]; } // only the readers in use stay in memory: phones have little
    const b = await bytes(name + '.onnx', name === 'det' ? 'line finder' : 'reader ' + name);
    if (name === THIRD.max && lend(name, b, keep)) { store[name] = away(name); return store[name]; } // the second big reader works on the other core
    store[name] = await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    if (name !== 'det' && !(name === BIG.max && keep.includes(THIRD.max))) lend(name, b, keep);
  }
  return store[name];
}

/* A second worker reads every other piece on another processor core. It gets the reader's bytes from here, so nothing is downloaded twice.
   If it cannot start or fails, this worker reads everything itself. */
const PHONE = /iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent || ''), sent = new Set(), lent = new Set(); // on a phone only the small reader is doubled: two big ones could need too much memory
let light = false, mate = null; let asked = 0; const asks = new Map(), HELPER = self.name === 'mate';
function lend(name, b, keep) {
  if (HELPER || light || mate === false || (navigator.hardwareConcurrency || 1) < 4 || PHONE && name !== 'fast' && name !== THIRD.max) return false;
  try {
    if (!mate) {
      mate = new Worker('worker.js', { name: 'mate' });
      const stop = () => { mate && mate.terminate(); mate = false; asks.forEach(f => f(null)); asks.clear(); };
      mate.onerror = e => { e.preventDefault?.(); stop(); };
      mate.onmessage = e => { if (e.data.fail) return stop(); if (e.data.up) return lent.add(e.data.up); // only a reader that has answered gets work
        const f = asks.get(e.data.ask); asks.delete(e.data.ask); f && f(e.data.r); };
    }
    mate.postMessage({ lend: name, b, keep }, [b.buffer]); sent.add(name); return true;
  } catch { mate = false; return false; }
}
const away = name => ({ // a reader that lives in the other worker; if that one fails, it is loaded here
  release() {},
  async run({ x }) {
    let r = null; if (mate) { const k = ++asked; r = await new Promise(ok => { asks.set(k, ok); mate.postMessage({ ask: k, run: name, o: x.data, P: x.dims[3] }); }); }
    if (r) return { p: { data: r.data, dims: r.dims } };
    if (store[name] && store[name].away) store[name] = await ort.InferenceSession.create(await bytes(name + '.onnx', 'reader ' + name), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    return store[name].run({ x });
  },
  away: true,
});
const ask = (s, model) => new Promise(ok => { const k = ++asked; asks.set(k, ok); mate.postMessage({ ask: k, s, model }); });

async function lists() {
  if (words) return;
  chars = [''].concat([...(await (await fetch('chars.txt')).text()).replace(/\n$/, '')]);
  const m = new Map();
  for (const l of new TextDecoder().decode(await bytes('words.txt', 'dictionary')).split('\n')) {
    const p = l.split(' '), v = -p[0] / 2;
    for (let i = 1; i < p.length; i++) if (!m.has(p[i])) m.set(p[i], v);
  }
  words = m;
}

/* ---------- pictures: {w,h,d} with d = RGBA bytes ---------- */
function turn(im, q) { // q quarter turns clockwise
  if (!q) return im;
  const { w, h } = im, s = new Uint32Array(im.d.buffer, im.d.byteOffset, w * h), W = q % 2 ? h : w, H = q % 2 ? w : h, o = new Uint32Array(W * H);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const X = q === 1 ? h - 1 - y : q === 2 ? w - 1 - x : y, Y = q === 1 ? x : q === 2 ? h - 1 - y : w - 1 - x;
    o[Y * W + X] = s[y * w + x];
  }
  return { w: W, h: H, d: new Uint8ClampedArray(o.buffer) };
}

function hull(P) {
  P.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = Q => { const h = []; for (const p of Q) { while (h.length > 1 && cr(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
  return half(P).concat(half(P.slice().reverse()));
}

function minRect(P) {
  const h = hull(P);
  if (h.length < 3) return null;
  let best = null;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length], t = Math.atan2(b[1] - a[1], b[0] - a[0]), c = Math.cos(t), s = Math.sin(t);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const p of h) { const x = p[0] * c + p[1] * s, y = p[1] * c - p[0] * s; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const A = (x1 - x0) * (y1 - y0);
    if (!best || A < best.A) { const mx = (x0 + x1) / 2, my = (y0 + y1) / 2; best = { A, cx: mx * c - my * s, cy: mx * s + my * c, w: x1 - x0, h: y1 - y0, t }; }
  }
  return best;
}

function rectAt(h, t) {
  const c = Math.cos(t), s = Math.sin(t), X = h.map(p => p[0] * c + p[1] * s), Y = h.map(p => p[1] * c - p[0] * s), x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  return { cx: mx * c - my * s, cy: mx * s + my * c, w: x1 - x0, h: y1 - y0, t };
}

function level(im, t) { // turn the whole page by a small angle, white around it
  const c = Math.cos(t), s = Math.sin(t), W = Math.round(im.w * Math.abs(c) + im.h * Math.abs(s)), H = Math.round(im.h * Math.abs(c) + im.w * Math.abs(s)), o = new Uint8ClampedArray(4 * W * H).fill(255), d = im.d;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x - W / 2, v = y - H / 2, X = u * c - v * s + im.w / 2, Y = u * s + v * c + im.h / 2;
    if (X < 0 || Y < 0 || X >= im.w - 1 || Y >= im.h - 1) continue;
    const a = X | 0, b = Y | 0, f = X - a, g = Y - b, z = 4 * (b * im.w + a), l = z + 4 * im.w, k = 4 * (y * W + x);
    for (let m = 0; m < 3; m++) o[k + m] = d[z + m] * (1 - f) * (1 - g) + d[z + 4 + m] * f * (1 - g) + d[l + m] * (1 - f) * g + d[l + 4 + m] * f * g;
  }
  return { w: W, h: H, d: o };
}

const flat = r => { let { w, h, t } = r; if (w < h) { [w, h] = [h, w]; t += Math.PI / 2; } while (t > Math.PI / 4) { t -= Math.PI / 2; [w, h] = [h, w]; } while (t < -Math.PI / 4) { t += Math.PI / 2; [w, h] = [h, w]; } return { cx: r.cx, cy: r.cy, w, h, t }; };

function split(p, W, px, r, H, deep = 0) { // a blob taller than one line is several lines that touch: be stricter until they come apart, else cut between them
  let x0 = 1e9, x1 = 0, y0 = 1e9, y1 = 0;
  for (const i of px) { const x = i % W, y = (i / W) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const w = x1 - x0 + 3, h = y1 - y0 + 3, z = new Float32Array(w * h), c = Math.cos(r.t), s = Math.sin(r.t), st = new Int32Array(w * h);
  for (const i of px) z[(((i / W) | 0) - y0 + 1) * w + i % W - x0 + 1] = p[i];
  let half = null;
  for (const thr of [.35, .5, .6, .7, .8, .88, .93, .96]) {
    const seen = new Uint8Array(w * h), S = [];
    for (let i0 = 0; i0 < w * h; i0++) {
      if (seen[i0] || z[i0] <= thr) continue;
      let top = 0, sum = 0, n = 0; const e = [], own = []; st[top++] = i0; seen[i0] = 1;
      while (top) { const a = st[--top]; let rim = false; sum += z[a]; n++; own.push((((a / w) | 0) + y0 - 1) * W + a % w + x0 - 1); for (const d of [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]) { const q = a + d; if (z[q] > thr) { if (!seen[q]) { seen[q] = 1; st[top++] = q; } } else rim = true; } if (rim) e.push([a % w + x0 - 1, ((a / w) | 0) + y0 - 1]); }
      if (e.length < 3) continue;
      let g = minRect(e); if (!g || Math.min(g.w, g.h) < 3) continue; g = flat(g);
      if (g.w * g.h > .25 * H * H) { g.px = own; S.push(g); }
    }
    const M = S.filter(g => g.w > 1.5 * H); // a tall narrow thing (stamp, watermark, bracket) may tie lines together: it does not count
    if (S.length < 2 || !M.length || M.reduce((a, g) => a + g.w, 0) < .55 * r.w) continue;
    const V = M.map(g => [g.cy * c - g.cx * s, g.cx * c + g.cy * s, g.w / 2]), top = Math.max(...M.map(g => g.h)), stacked = V.some(f => V.some(g => Math.abs(f[0] - g[0]) > .6 * H && Math.min(f[1] + f[2], g[1] + g[2]) - Math.max(f[1] - f[2], g[1] - g[2]) > .3 * Math.min(f[2], g[2])));
    const line = g => ({ cx: g.cx, cy: g.cy, t: g.t, w: g.w + .3 * H, h: Math.max(g.h, H) });
    if (top < 1.45 * H && (stacked || top < .55 * r.h)) return S.filter(g => g.w > 1.5 * H || g.h < 1.45 * H).map(line);
    if (stacked && top >= 1.45 * H && !half && deep < 3) half = () => S.filter(g => g.w > 1.5 * H || g.h < 1.45 * H).flatMap(g => g.h >= 1.45 * H ? split(p, W, g.px, g, H, deep + 1) : [line(g)]);
  }
  if (half) return half();
  const n = Math.round(r.h / H), hb = Math.max(4, Math.floor(r.h));
  if (n < 2) return [r];
  const f0 = new Float32Array(hb + 1), e = [0]; for (const i of px) { const v = Math.round(((i / W | 0) - r.cy) * c - (i % W - r.cx) * s + r.h / 2); if (v >= 0 && v <= hb) f0[v] += p[i] / r.w; }
  const f = f0.map((_, i) => ((f0[i - 1] || 0) + f0[i] + (f0[i + 1] || 0)) / 3), peak = (a, b) => { let m = 0; for (let i = a; i < b; i++) m = Math.max(m, f[i]); return m; };
  for (let k = 1; k < n; k++) { const m = k * hb / n, lo = Math.floor(Math.max(e[e.length - 1] + .4 * H, m - .35 * hb / n)), hi = Math.floor(m + .35 * hb / n) + 1; let b = hi > lo ? lo : Math.floor(m); for (let i = lo; i < hi; i++) if (f[i] < f[b]) b = i; e.push(b); }
  e.push(hb);
  for (let k = 1; k < n; k++) if (f[e[k]] > (r.w > 7 * r.h ? .92 : .72) * Math.min(peak(e[k - 1], e[k] + 1), peak(e[k], e[k + 1]))) return [r]; // no gap inside: one line of big letters
  return e.slice(1).map((y, k) => { const v = (y + e[k]) / 2 - hb / 2; return { cx: r.cx - v * s, cy: r.cy + v * c, w: r.w, h: Math.max(4, y - e[k]), t: r.t }; });
}

async function detect(im, side = 1280) {
  const m = Math.max(im.w, im.h), k = Math.min(m < 900 ? 1.6 : 1, side / m), w = Math.max(32, Math.round(im.w * k / 32) * 32), h = Math.max(32, Math.round(im.h * k / 32) * 32);
  const x = new Float32Array(3 * w * h), mean = [.485, .456, .406], sd = [.229, .224, .225], n = Math.max(1, Math.round(im.w / w)), d = im.d;
  for (let y = 0; y < h; y++) for (let i = 0; i < w; i++) {
    let r = 0, g = 0, b = 0;
    for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) {
      const fx = Math.min(im.w - 1.001, Math.max(0, (i + (u + .5) / n) * im.w / w - .5)), fy = Math.min(im.h - 1.001, Math.max(0, (y + (v + .5) / n) * im.h / h - .5)), a = fx | 0, c = fy | 0, p = fx - a, q = fy - c, o = 4 * (c * im.w + a), e = o + 4 * im.w, A = (1 - p) * (1 - q), B = p * (1 - q), C = (1 - p) * q, D = p * q;
      r += d[o] * A + d[o + 4] * B + d[e] * C + d[e + 4] * D; g += d[o + 1] * A + d[o + 5] * B + d[e + 1] * C + d[e + 5] * D; b += d[o + 2] * A + d[o + 6] * B + d[e + 2] * C + d[e + 6] * D;
    }
    const z = 255 * n * n, o = y * w + i; // the finder was trained on blue-green-red order
    x[o] = (b / z - mean[0]) / sd[0]; x[o + w * h] = (g / z - mean[1]) / sd[1]; x[o + 2 * w * h] = (r / z - mean[2]) / sd[2];
  }
  const s = await session('det'), R = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, h, w]) }), p = R[s.outputNames[0]].data, seen = new Uint8Array(w * h), st = new Int32Array(w * h), found = [], out = [], sx = im.w / w, sy = im.h / h;
  for (let i0 = 0; i0 < w * h; i0++) {
    if (seen[i0] || p[i0] <= .2) continue;
    let top = 0, sum = 0, cnt = 0; const edge = [], px = [];
    st[top++] = i0; seen[i0] = 1;
    while (top) {
      const c = st[--top], X = c % w, Y = (c / w) | 0; let rim = X === 0 || Y === 0 || X === w - 1 || Y === h - 1;
      sum += p[c]; cnt++; px.push(c);
      for (let v = -1; v < 2; v++) for (let u = -1; u < 2; u++) {
        const a = X + u, b = Y + v;
        if (a < 0 || b < 0 || a >= w || b >= h) continue;
        const q = b * w + a;
        if (p[q] > .2) { if (!seen[q]) { seen[q] = 1; st[top++] = q; } } else rim = true;
      }
      if (rim) edge.push([X, Y]);
    }
    if (edge.length < 3 || sum / cnt < .4) continue;
    const r = minRect(edge);
    if (!r || Math.min(r.w, r.h) < 3) continue;
    found.push({ r, h: hull(edge), px });
  }
  const tilt = med(found.map(f => flat(f.r)).filter(r => r.w > 3 * r.h).map(r => r.t)), boxes = [];
  for (const { r, h: H, px } of found) boxes.push({ r: flat(Math.max(r.w, r.h) < 2.5 * Math.min(r.w, r.h) ? rectAt(H, tilt) : r), px });
  const long = boxes.map(b => b.r).filter(r => r.w > 4 * r.h).map(r => r.h), LH = long.length > 3 ? med(long) : 0, rects = [];
  for (const { r, px } of boxes) if (LH && r.h > 1.55 * LH && r.w > 1.5 * LH) rects.push(...split(p, w, px, r, LH)); else rects.push(r);
  for (const r of rects) {
    const g = 1.5 * r.w * r.h / (2 * (r.w + r.h)); let a = r.w + 2 * g, b = r.h + 2 * g, t = r.t;
    if (a < b) { [a, b] = [b, a]; t += Math.PI / 2; }
    while (t > Math.PI / 4) { t -= Math.PI / 2; [a, b] = [b, a]; }
    while (t < -Math.PI / 4) { t += Math.PI / 2; [a, b] = [b, a]; }
    out.push({ cx: r.cx * sx, cy: r.cy * sy, w: a * sx, h: b * sy, t });
  }
  return out;
}

/* ---------- reading one line ---------- */
function strip(im, b, flip) { // cut the tilted box out as a grey strip, 48 pixels high
  const H = 48, W = Math.max(8, Math.min(2400, Math.round(b.w * H / b.h))), P = Math.ceil((W + 8) / 8) * 8, o = new Float32Array(H * P).fill((127 / 255 - .5) / .5), c = Math.cos(b.t), s = Math.sin(b.t), k = b.h / H, n = Math.max(1, Math.min(4, Math.round(k))), d = im.d;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      let u = ((x + (i + .5) / n) / W - .5) * b.w, q = ((y + (j + .5) / n) / H - .5) * b.h;
      if (flip) { u = -u; q = -q; }
      const X = Math.min(im.w - 1.001, Math.max(0, b.cx + u * c - q * s - .5)), Y = Math.min(im.h - 1.001, Math.max(0, b.cy + u * s + q * c - .5)), a = X | 0, e = Y | 0, f = X - a, g = Y - e, z = 4 * (e * im.w + a), l = z + 4 * im.w, G = m => d[m] * .299 + d[m + 1] * .587 + d[m + 2] * .114;
      v += G(z) * (1 - f) * (1 - g) + G(z + 4) * f * (1 - g) + G(l) * (1 - f) * g + G(l + 4) * f * g;
    }
    o[y * P + x] = (v / (n * n) / 255 - .5) / .5;
  }
  if (W < 40) { // a lone mark needs paper around it
    const n = Math.ceil((56 - W) / 2), W2 = W + 2 * n, P2 = Math.ceil((W2 + 8) / 8) * 8, q = new Float32Array(H * P2).fill((127 / 255 - .5) / .5), v = []; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) v.push(o[y * P + x]);
    const g = v.slice().sort((a, b) => a - b)[Math.floor(v.length * .85)];
    for (let y = 0; y < H; y++) for (let x = 0; x < W2; x++) q[y * P2 + x] = x >= n && x < n + W ? o[y * P + x - n] : g;
    return ink(q, W2, P2);
  }
  return ink(o, W, P);
}
function ink(o, W, P) { // faint writing on light paper is made darker
  const v = []; for (let y = 0; y < 48; y++) for (let x = 0; x < W; x++) v.push(o[y * P + x]);
  const s = Float32Array.from(v).sort(), at = f => (s[Math.floor(f * (s.length - 1))] * .5 + .5) * 255, a = at(.01), b = at(.7), u = Math.max(b, 200), k = 130 / Math.max(b - a, 8);
  if (b - a < 80 && at(.5) > 90) for (let y = 0; y < 48; y++) for (let x = 0; x < W; x++) { const i = y * P + x; o[i] = (Math.max(0, Math.min(255, ((o[i] * .5 + .5) * 255 - b) * k + u)) / 255 - .5) / .5; }
  return { o, W, P };
}

const EDGE = /^[।,.\-:;()"'!?/|*]+|[।,.\-:;()"'!?/|*]+$/g;
const AFTER = new Set('pcs pic mtr mts doz box set nos pkt bag ltr gms inch feet days hrs min year yrs mm cm'.split(' '));
function odd(w) { // a digit in the middle of a word, or one stuck to its front: sch6me, 2inc
  const n = (w.match(/[0-9]/g) || []).length; if (!n || !/^[A-Za-z0-9]+$/.test(w) || (w.match(/[A-Za-z]/g) || []).length < 2 * n) return false;
  const m = w.match(/^[0-9]([A-Za-z]{3,})$/); return /[A-Za-z][0-9]+[A-Za-z]/.test(w) || !!m && !AFTER.has(m[1].toLowerCase());
}
function prior(w) {
  w = w.replace(EDGE, ''); if (odd(w)) return -15 - .25 * w.length;
  if (!w || /[\d०-९]/.test(w) || !/[A-Za-z\u0900-\u097f]/.test(w)) return -9;
  const v = words.get(w) ?? words.get(w.toLowerCase());
  return v ?? -15 - .25 * [...w].length;
}

function beam(p, T, C) { // letters that are likely AND form words people use
  const al = .2; let B = new Map([['', [1, 0, 0]]]);
  const last = s => s.slice(s.lastIndexOf(' ') + 1);
  for (let t = 0; t < T; t++) {
    const o = t * C, bl = p[o];
    if (bl > .9995) { for (const [k, v] of B) B.set(k, [(v[0] + v[1]) * bl, 0, v[2]]); continue; }
    const top = [];
    for (let c = 1; c < C; c++) if (p[o + c] > 1e-3) top.push(c);
    top.sort((a, b) => p[o + b] - p[o + a]); top.length = Math.min(top.length, 5);
    const N = new Map();
    for (const [k, [pb, pn, l]] of B) {
      const e = k ? k[k.length - 1] : null, q = N.get(k) || [0, 0, l];
      N.set(k, [q[0] + (pb + pn) * bl, q[1], l]);
      for (const c of top) {
        const ch = chars[c], pc = p[o + c]; let add = (pb + pn) * pc;
        if (ch === e) { const z = N.get(k); z[1] += pn * pc; add = pb * pc; }
        if (add <= 0) continue;
        const kk = k + ch, z = N.get(kk) || [0, 0, ch === ' ' && e !== ' ' ? l + al * prior(last(k)) : l];
        z[1] += add; N.set(kk, z);
      }
    }
    const L = [...N].sort((a, b) => Math.log(b[1][0] + b[1][1] + 1e-300) + b[1][2] - Math.log(a[1][0] + a[1][1] + 1e-300) - a[1][2]).slice(0, 10), m = Math.max(...L.map(x => x[1][0] + x[1][1]));
    B = new Map(L.map(([k, v]) => [k, [v[0] / m, v[1] / m, v[2]]]));
  }
  let best = '', s = -1e9;
  for (const [k, v] of B) { const z = Math.log(v[0] + v[1] + 1e-300) + v[2] + al * prior(last(k)); if (z > s) { s = z; best = k; } }
  return best;
}

function fixdate(t) { // a line that is a date: no gaps around its marks, and a straight stroke read as 1 becomes a slash when that alone makes it a real date
  const m = t.trim().match(/^((?:date|dt|दिनांक|ता)\s*[.:;-]*\s*)?([\doOlI|\/.\-\s]{5,16})$/i);
  if (!m || !/\d/.test(m[2])) return t;
  const a = m[1] || '', b = m[2].trim().replace(/\s*([\/.\-|])\s*/g, '$1').replace(/(\d)[oO]/g, '$10').replace(/[oO](?=\d)/g, '0'), ok = (d, o, y) => +d >= 1 && +d <= 31 && +o >= 1 && +o <= 12 && (y.length === 2 || (+y >= 1900 && +y <= 2099));
  for (const [p, s] of [[/^(\d{1,2})([\/.\-])(\d{1,2})[\/.\-](\d{4}|\d{2})$/, 0], [/^(\d{1,2})(\/)(\d{1,2})[1lI|]((?:19|20)\d\d)$/, 1], [/^(\d{1,2})[1lI|](\d{1,2})(\/)((?:19|20)\d\d|\d\d)$/, 2], [/^(\d{1,2})(\/)(\d{1,2})\s((?:19|20)\d\d)$/, 1]]) {
    const q = b.match(p); if (!q) continue;
    const [d, o, y] = s === 2 ? [q[1], q[2], q[4]] : [q[1], q[3], q[4]];
    if (ok(d, o, y) && (s !== 2 || a || y.length === 4)) return a + (s === 0 ? b : `${d}/${o}/${y}`);
  }
  return t;
}
function decode(p, T, C) { // the plain reading, the reading with the word list, and how sure each word is
  let prev = 0, g = '', sum = 0, n = 0, low = 1; const wl = [1];
  for (let t = 0; t < T; t++) {
    let k = 0; for (let c = 1; c < C; c++) if (p[t * C + c] > p[t * C + k]) k = c;
    if (k && k !== prev) { const v = p[t * C + k]; g += chars[k]; sum += v; n++; low = Math.min(low, v); if (chars[k] === ' ') wl.push(1); else wl[wl.length - 1] = Math.min(wl[wl.length - 1], v); }
    prev = k;
  }
  let text = g.trim() && low < .97 ? beam(p, T, C) : g; const A = text.split(' '), G = g.split(' ');
  if (A.length !== G.length && A.length < G.length / 2) text = g;
  return { g, text, conf: n ? sum / n : 0, wl };
}
let index = null;
function likely(p, T, C, s) { // how well a text fits what a reader saw (log probability over all ways to place the letters)
  index = index || new Map(chars.map((c, i) => [c, i])); const y = [...s].map(c => index.get(c)), S = 2 * y.length + 1, lg = (t, k) => Math.log(Math.max(p[t * C + k], 1e-6));
  const add = (a, b) => a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a)), e = i => i & 1 ? y[i >> 1] : 0; let A = new Float64Array(S).fill(-1e9); A[0] = lg(0, 0); if (S > 1) A[1] = lg(0, y[0]);
  for (let t = 1; t < T; t++) {
    const B = new Float64Array(S);
    for (let i = 0; i < S; i++) { let v = A[i]; if (i > 0) v = add(v, A[i - 1]); if (i > 1 && i & 1 && e(i) !== e(i - 2)) v = add(v, A[i - 2]); B[i] = v + lg(t, e(i)); }
    A = B;
  }
  return S > 1 ? add(A[S - 1], A[S - 2]) : A[0];
}
const SURE = .95;
const read = (im, b, model, flip) => readStrip(strip(im, b, flip), model);
const pause = () => new Promise(ok => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); ok(); }; c.port2.postMessage(0); });
async function share(L, model, note) { // two workers take the next unread piece in turn
  const R = []; let i = 0, n = 0;
  const work = async far => {
    while (far && mate && i < L.length && !team(model).every(m => lent.has(m))) await new Promise(ok => setTimeout(ok, 40));
    while (i < L.length && (!far || mate)) {
      const k = i++; R[k] = (far && await ask(L[k], model)) || await readStrip(L[k], model); n++; if (note) say('reading', { done: n, all: L.length });
      if (!far) await pause(); // lets the other worker's answers in
    }
  };
  await Promise.all(mate && !THIRD[model] && team(model).every(m => sent.has(m)) && L.length > 3 ? [work(true), work(false)] : [work(false)]);
  return R;
}
let shelf = null; // the word list sorted by length, with a fingerprint of the letters in each word
const mask = w => { let m = 0; for (let i = 0; i < w.length; i++) m |= 1 << (w.charCodeAt(i) * 7 % 31); return m; }, ones = v => { v -= v >>> 1 & 0x55555555; v = (v & 0x33333333) + (v >>> 2 & 0x33333333); return Math.imul(v + (v >>> 4) & 0x0f0f0f0f, 0x01010101) >>> 24; }, hindi = w => w >= '\u0900' && w <= '\u097f\uffff';
function near(w, far) { // the words that are only a letter or two away
  if (!shelf) { shelf = new Map(); for (const x of words.keys()) if (x.length >= 3) { const k = x.length + (hindi(x) ? 'h' : 'e'); if (!shelf.has(k)) shelf.set(k, { W: [], M: [] }); const s = shelf.get(k); s.W.push(x); s.M.push(mask(x)); } }
  const m = mask(w), C = [];
  for (let n = w.length - far; n <= w.length + far; n++) { const s = shelf.get(n + (hindi(w) ? 'h' : 'e')); if (s) for (let i = 0; i < s.W.length; i++) if (ones(s.M[i] ^ m) <= 2 * far) { const e = edits(w, s.W[i]); if (e <= far) C.push([e, -words.get(s.W[i]), s.W[i]]); } }
  return C.sort((a, b) => a[0] - b[0] || a[1] - b[1] || (a[2] < b[2] ? -1 : 1)).slice(0, 24).map(c => c[2]);
}
function mend(D, conf, Z, C) { // a word that no list knows and that was not read clearly: the nearest known words are proposed, and the readers' own odds decide
  let base = null; const F = Z.reduce((a, z) => a + z[2], 0), fit = E => Z.reduce((a, z) => a + z[2] * likely(z[0], z[1], C, E.join(' ')), 0);
  for (let i = 0; i < D.length; i++) {
    const w = D[i], c = w.replace(/^[।,.\-:;()"'!?/|*]+|[।,.\-:;()"'!?/|*]+$/g, '');
    if (conf[i] > .98 || c.length < 4 || !(/^(?:[A-Za-z']+|[\u0900-\u0963\u0970-\u097f]+)$/.test(c) || odd(c)) || prior(w) >= -15) continue;
    if (base === null) base = fit(D);
    let best = [0, w, base]; const up = 2 * [...c].filter(a => a >= 'A' && a <= 'Z').length > c.length, first = c[0] >= 'A' && c[0] <= 'Z';
    for (const x of near(c.toLowerCase(), c.length < 6 ? 1 : 2)) {
      const y = w.replace(c, () => up ? x.toUpperCase() : first ? x[0].toUpperCase() + x.slice(1) : x); if ([...y].some(a => !index.has(a))) continue;
      const v = fit([...D.slice(0, i), y, ...D.slice(i + 1)]), g = v - base + F * (words.get(x) - prior(w)) - 1; if (g > best[0]) best = [g, y, v];
    }
    if (best[1] !== w) { D = [...D.slice(0, i), best[1], ...D.slice(i + 1)]; base = best[2]; }
  }
  return D.join(' ');
}
function stretch(o, W, P) { // the same strip 1.5 times as wide, straight lines between the columns
  const V = Math.floor(W * 1.5), Q = Math.ceil((V + 8) / 8) * 8, n = new Float32Array(48 * Q).fill((127 / 255 - .5) / .5);
  for (let x = 0; x < V; x++) { const u = Math.max(0, Math.min(W - 1, (x + .5) * W / V - .5)), a = Math.floor(u), b = Math.min(W - 1, a + 1), f = u - a; for (let y = 0; y < 48; y++) n[y * Q + x] = o[y * P + a] * (1 - f) + o[y * P + b] * f; }
  return { o: n, W: V, P: Q };
}
async function readStrip(s, model) {
  const { o, W, P } = s, run = async (m, o, P) => (await (await session(m, team(model))).run({ x: new ort.Tensor('float32', o, [1, 1, 48, P]) })).p;
  let e = null, q = null, d, p, T, C;
  if (PARTNER[model]) { // the small reader goes first: what it is sure about is not read again
    C = chars.length; T = Math.min(P >> 2, (W >> 2) + 1); q = s.q || (await run(PARTNER[model], o, P)).data; e = decode(q, T, C);
  }
  const quick = e && e.g.trim() && Math.min(...e.wl) >= SURE && e.text.split(' ').every(w => prior(w) >= -15); // sure, and every word is a known one
  const w = THIRD[model] && !quick ? stretch(o, W, P) : null, far = w && run(THIRD[model], w.o, w.P); // runs beside the next one
  if (quick) { d = e; p = q; } else { const z = await run(file(model), o, P); C = z.dims[2]; T = Math.min(z.dims[1], (W >> 2) + 1); p = z.data; d = decode(p, T, C); }
  let text = d.text; if (!d.g.trim()) return { q: PARTNER[model] ? null : p, text: '', conf: 0, unsure: [] };
  const Z = [[p, T, 1]], tips = [d.text, d.g];
  if (w) { const z = await far, t3 = Math.min(z.dims[1], (w.W >> 2) + 1), f = decode(z.data, t3, C); Z.push([z.data, t3, 1]); tips.push(f.text, f.g); }
  if (e && !quick) { Z.push([q, Math.min(P >> 2, (W >> 2) + 1), /[\u0900-\u097f]/.test(d.g) ? .25 : .7]); tips.push(e.text, e.g); }
  const S = [...new Set(tips)].filter(c => c.trim()), F = Z.reduce((a, z) => a + z[2], 0);
  if (Z.length > 1 && S.some(c => c !== d.text)) { // where the readers differ, all of them judge every proposal
    let best = -Infinity; for (const c of S) { const v = Z.reduce((a, z) => a + z[2] * likely(z[0], z[1], C, c), 0) + F * .2 * c.split(/\s+/).filter(Boolean).reduce((a, k) => a + prior(k), 0); if (v > best) { best = v; text = c; } }
  }
  const parts0 = text.split(/\s+/).filter(Boolean); if (parts0.length === d.wl.length) text = mend(parts0, d.wl, Z, C);
  const U = text.split(' '), E = e && !quick ? e.text.split(' ') : null; // a word is doubtful when its letters are, or when the two readers differ or no word list knows it and it was not read clearly
  const doubt = (w, i) => w.length > 1 && (!PARTNER[model] ? d.wl[i] < .45 || d.wl[i] < .65 && prior(w) < -15 : d.wl[i] < .6 || d.wl[i] < .8 && (prior(w) < -15 || E !== null && (E.length !== U.length || E[i] !== w)));
  return { q: PARTNER[model] ? null : p, text: fixdate(text.replace(/\s+/g, ' ').trim()), conf: d.conf, unsure: U.length === d.wl.length ? U.filter(doubt) : [] };
}

/* ---------- layout ---------- */
const med = a => { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function rows(S) {
  const R = [];
  for (const g of [...S].sort((a, b) => a.cy - b.cy)) {
    const r = R.slice(-4).reverse().find(r => Math.abs(med(r.map(q => q.cy)) - g.cy) < .5 * Math.min(g.h, med(r.map(q => q.h))) && r.every(q => Math.min(q.x1, g.x1) - Math.max(q.x0, g.x0) < .5 * Math.min(q.x1 - q.x0, g.x1 - g.x0)));
    if (r) r.push(g); else R.push([g]);
  }
  return R.map(r => r.sort((a, b) => a.x0 - b.x0)).sort((a, b) => med(a.map(g => g.cy)) - med(b.map(g => g.cy)));
}

function columns(R) {
  const a = Math.min(...R.flat().map(g => g.x0)), b = Math.max(...R.flat().map(g => g.x1)), n = 600, cov = new Float32Array(n), C = [];
  for (const r of R) { const z = new Uint8Array(n); for (const g of r) z.fill(1, ((g.x0 - a) / (b - a + 1) * n) | 0, (((g.x1 - a) / (b - a + 1) * n) | 0) + 1); z.forEach((v, i) => cov[i] += v); }
  for (let i = 0; i < n;) { if (cov[i] > .1 * R.length) { let j = i; while (j < n && cov[j] > .1 * R.length) j++; C.push([a + i / n * (b - a), a + j / n * (b - a)]); i = j; } else i++; }
  return C;
}

// is this really a table, and not a drawing, a formula or a sentence with wide gaps? (same as regular() in src/minipini.py)
function regular(T, C) {
  const full = T.filter(r => r.length >= 3), P = full.flat(), H = med(P.map(g => g.h));
  if ((T.slice(0, 3).flat().map(g => g.text).join(' ').match(HEADS) || []).length >= 2 || (P.map(g => g.text).join(' ').match(/\d\.\d\d(?!\d)/g) || []).length >= 4) return true;
  if (full.length < 3 || P.filter(g => !/[\p{L}\p{N}\p{M}]/u.test(g.text)).length >= .25 * P.length) return false;
  const col = new Map(); let n = 0, ok = 0;
  full.forEach((r, i) => r.forEach(g => { let k = 0, b = -1e9; C.forEach((c, j) => { const v = Math.min(g.x1, c[1]) - Math.max(g.x0, c[0]); if (v > b) { b = v; k = j; } }); if (!col.has(k)) col.set(k, new Map()); const q = col.get(k), o = q.get(i) || [g.x0, g.x1]; q.set(i, [Math.min(o[0], g.x0), Math.max(o[1], g.x1)]); }));
  for (const q of col.values()) {
    const V = [...q.values()]; n += V.length; if (V.length < 2) continue;
    ok += Math.max(...[v => v[0], v => v[1], v => (v[0] + v[1]) / 2].map(f => { const m = med(V.map(f)); return V.filter(v => Math.abs(f(v) - m) <= .8 * H).length; }));
  }
  return n >= .5 * full.length * C.length && ok >= .8 * n;
}

function tables(R) {
  const out = [];
  for (let i = 0; i < R.length;) {
    if (R[i].length < 3) { i++; continue; }
    let last = i;
    for (let j = i + 1; j < R.length && j - last <= 4; j++) {
      if (med(R[j].map(g => g.cy)) - med(R[last].map(g => g.cy)) > 5.5 * med(R[last].map(g => g.h)) * (j - last)) break;
      if (R[j].length >= 3) last = j;
    }
    const full = R.slice(i, last + 1).filter(r => r.length >= 3);
    if (full.length >= 2) {
      const C = columns(full), L = full.flat().map(g => g.text.length);
      if (C.length >= 3 && L.reduce((a, b) => a + b) / L.length < 28 && med(full.map(r => r.length)) >= .6 * C.length && regular(R.slice(i, last + 1), C)) { out.push([i, last, C]); i = last + 1; continue; }
    }
    i++;
  }
  return out;
}

const LET = { S: '5', s: '5', O: '0', o: '0', I: '1', l: '1', '|': '1', '।': '1', A: '4', B: '8', Z: '2' }, digits = v => v.replace(/[SsOoIl|।ABZ]/g, c => LET[c]);
const tidy = t => t.replace(/(\d)\s?\/\s?[.,](?=\s|$)/g, '$1/-').replace(/\s*[।|]\s*(?=(?:किलो|ग्राम|लीटर|मीटर|इंच|दर्जन|kg|gm|ml|cm|mm)(?![A-Za-z]))/g, ' 1 ').replace(/(^|[^A-Za-z0-9])([SOoIl0-9]{1,4})(?=\s?(?:kg|g|gm|ml|mm|cm|L|W|किलो|ग्राम|लीटर|मीटर|इंच)(?![A-Za-z]))/g, (m, a, b) => a + digits(b));

function numbers(T) { // in number columns, look-alike letters become digits and lost decimal points come back
  for (let c = 0; c < T[0].length; c++) {
    const V = T.slice(1).map(r => r[c].trim()).filter(Boolean);
    if (V.length < 2 || V.filter(v => /^[₹\d.,\s]+$/.test(v)).length < .55 * V.length) continue;
    const money = V.filter(v => /^[₹\s]*[\d,]*\.\d\d$/.test(v)).length >= .5 * V.length;
    for (const r of T.slice(1)) {
      let v = r[c].trim();
      if (!/^[₹\d.,\sSsOoIl|।ABZ]+$/.test(v) || (v.length > 2 && v.replace(/\D/g, '').length < .5 * v.length)) continue;
      v = digits(v);
      if (money && !/^(₹\s?)?\d{1,3}(,\d{2,3})*\.\d\d$/.test(v) && (/[.,]\d\d$/.test(v) || /,\d{4,5}$/.test(v))) {
        const d = v.replace(/\D/g, ''), a = d.slice(0, -2); let h = a.slice(0, -3); const g = [];
        while (h.length > 2) { g.unshift(h.slice(-2)); h = h.slice(0, -2); }
        if (a) v = (v.includes('₹') ? '₹ ' : '') + [...(h ? [h] : []), ...g, a.slice(-3)].join(',') + '.' + d.slice(-2);
      }
      r[c] = v;
    }
  }
  const v = T.slice(1).map(r => /^\d{1,3}$/.test(r[0].trim()) ? +r[0] : null); // row numbers: between 3 and 5 there can only be a 4
  for (let k = 1; k < v.length - 1; k++) if (v[k - 1] != null && v[k + 1] === v[k - 1] + 2 && v[k] !== v[k - 1] + 1 && T[k + 1][0].trim().length <= 2) { v[k] = v[k - 1] + 1; T[k + 1][0] = String(v[k]); }
  return T;
}

function newsCols(S, depth = 0) { // newspaper columns: groups of pieces in reading order
  const R = rows(S);
  if (depth > 3 || R.length < 6) return [S];
  const a = Math.min(...S.map(g => g.x0)), b = Math.max(...S.map(g => g.x1)), h = med(S.map(g => g.h)); let best = null;
  for (let k = 0; k < 41; k++) {
    const x = a + (.2 + .6 * k / 40) * (b - a); let run = [], cur = [];
    for (const r of [...R, null]) { if (r && !r.some(g => g.x0 < x - .3 * h && g.x1 > x + .3 * h)) cur.push(r); else { if (cur.length > run.length) run = cur; cur = []; } }
    const A = run.flat(), l = A.filter(g => (g.x0 + g.x1) / 2 < x), q = A.filter(g => (g.x0 + g.x1) / 2 >= x), L = z => med(z.map(g => g.text.length));
    if (l.length >= 4 && q.length >= 4 && L(l) >= 12 && L(q) >= 12 && (!best || run.length > best.run.length)) best = { run, l, q };
  }
  if (!best || best.run.length < 5) return [S];
  const top = R.slice(0, R.indexOf(best.run[0])).flat(), bot = R.slice(R.indexOf(best.run[best.run.length - 1]) + 1).flat();
  return [...(top.length ? [top] : []), ...newsCols(best.l, depth + 1), ...newsCols(best.q, depth + 1), ...(bot.length ? newsCols(bot, depth + 1) : [])];
}

function joinHeads(G, C) { // a heading that sits beside its numbers, not above them, still belongs to them
  for (let c = 0; c < G[0].length; c++) {
    if (!G[0][c] || G.length < 3 || G.slice(1).some(r => r[c])) continue;
    const near = [c - 1, c + 1].filter(k => k >= 0 && k < G[0].length && !G[0][k] && G.slice(1).some(r => r[k])).sort((a, b) => Math.max(C[a][0] - C[c][1], C[c][0] - C[a][1]) - Math.max(C[b][0] - C[c][1], C[c][0] - C[b][1]));
    if (!near.length) continue;
    G[0][near[0]] = G[0][c]; G.forEach(r => r.splice(c, 1)); C = C.filter((_, k) => k !== c); c--;
  }
}

function titled(i, b, R, x0, x1, H) { // first line, short and centred over full lines: a title
  const l = b.x - x0, r = x1 - b.x1, n = R[1];
  return i === 0 && R.length > 2 && b.text.length < 60 && l > .04 * (x1 - x0) && r > .04 * (x1 - x0) && Math.min(l, r) > .5 * Math.max(l, r) && n.length === 1 && n[0].x1 > b.x1 + .5 * H;
}
function glue(a, b) { // a word broken over two lines
  if (/[a-z]-$/.test(a)) return a.slice(0, -1) + b;
  const m = a.match(/([\u0900-\u097f]+)-$/), q = b.match(/^[\u0900-\u097f]+/);
  return m && q && words.has(m[1] + q[0]) ? a.slice(0, -1) + b : a + ' ' + b;
}
const BUL = /^\s*([-•*–·●▪]|\(?[0-9०-९]{1,2}[.)]|\(?[a-zA-Zक-ह][.)])\s+(?=\S)/;

function layout(S) {
  const H = med(S.map(g => g.h)), out = [];
  for (const grp of newsCols(S)) {
    const R = rows(grp), T = new Map(tables(R).map(t => [t[0], t])), x0 = Math.min(...grp.map(g => g.x0)), x1 = Math.max(...grp.map(g => g.x1));
    for (let i = 0; i < R.length;) {
      if (T.has(i)) {
        const [, j, C] = T.get(i), G = [];
        for (const r of R.slice(i, j + 1)) {
          const row = C.map(() => '');
          for (const g of r) { let k = 0, b = -1e9; C.forEach((c, n) => { const v = Math.min(g.x1, c[1]) - Math.max(g.x0, c[0]); if (v > b) { b = v; k = n; } }); row[k] = (row[k] + ' ' + g.text).trim(); }
          const f = row.findIndex(Boolean), up = G[G.length - 1];
          if (up && f > 0 && C.length > 2 && row.filter(Boolean).length === 1 && up[f]) up[f] += ' ' + row[f]; else G.push(row); // wrapped cell text belongs to the row above
        }
        joinHeads(G, C);
        const q = R.slice(i, j + 1).flat(); out.push({ type: 'table', rows: numbers(G), y: Math.min(...q.map(g => g.cy - g.h / 2)), y1: Math.max(...q.map(g => g.cy + g.h / 2)) }); i = j + 1; continue;
      }
      const r = R[i++], h = Math.max(...r.map(g => g.h)), parts = r.map(g => g.text), text = parts.join('  '), y = Math.min(...r.map(g => g.cy - g.h / 2)), y1 = Math.max(...r.map(g => g.cy + g.h / 2)), b = { text, parts, h, y, y1, x: r[0].x0, x1: r[r.length - 1].x1 };
      if (r.length > 1 && r[1].x0 - r[0].x1 > 1.5 * H) b.type = 'pair';
      else if (BUL.test(text)) b.type = 'list';
      else if ((h > 1.35 * H && text.length < 70 && b.x1 - b.x < .8 * (x1 - x0)) || titled(i - 1, b, R, x0, x1, H)) { b.type = 'heading'; b.level = h > 1.8 * H ? 1 : 2; }
      else {
        const p = out[out.length - 1];
        if (p && (p.type === 'paragraph' || p.type === 'list') && y - p.y1 < 1.1 * H && y1 > p.y1 && Math.abs(h - p.h) < .7 * H && p.x1 > x1 - .18 * (x1 - x0) && (p.type === 'paragraph' || b.x > p.x + .3 * H)) {
          p.text = glue(p.text, text); p.y1 = y1; p.x1 = b.x1; continue;
        }
        b.type = 'paragraph';
      }
      out.push(b);
    }
  }
  return out;
}

/* ---------- bills ---------- */
function num(t) {
  t = t.replace(/[०-९]/g, c => c.charCodeAt(0) - 0x966).replace(/[₹$€£\s]|Rs\.?|रु\.?/g, '').replace(/^[/\-=:।]+|[/\-=:।]+$/g, '').replace(/^(\d[\d,]*),(\d{2})$/, '$1.$2');
  return /^\d[\d,]*(\.\d{1,2})?$/.test(t) ? parseFloat(t.replace(/,/g, '')) : null;
}
function gstin(g) {
  const A = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'; let s = 0;
  for (let i = 0; i < 14; i++) { const p = A.indexOf(g[i]) * (1 + i % 2); s += (p / 36 | 0) + p % 36; }
  return A[(36 - s % 36) % 36] === g[14];
}
const HEAD = { item: /item|description|particular|product|goods|विवरण|वस्तु|सामान|नाम/i, qty: /qty|quantity|मात्रा|नग/i, rate: /rate|price|दर|मूल्य|भाव/i, amount: /amount|total|राशि|रकम|कुल|योग/i };
const TOT = [['subtotal', /sub\s*-?total|taxable|उप\s*योग/i], ['cgst', /c\s*gst/i], ['sgst', /s\s*gst/i], ['igst', /i\s*gst/i], ['discount', /discount|छूट/i], ['total', /grand\s*total|net\s*(amount|payable)|amount\s*(due|payable)|total|कुल\s*(राशि|योग)?|देय/i]];

function findGstin(lines) { // look-alikes put right: the pattern fixes which places are digits and which are letters
  const D = { O: '0', Q: '0', D: '0', I: '1', L: '1', S: '5', B: '8', Z: '2', G: '6', A: '4' }, L = { 0: 'O', 1: 'I', 5: 'S', 8: 'B', 2: 'Z', 6: 'G', 4: 'A' };
  for (const t of lines) {
    let u = t.toUpperCase(); const tag = u.includes('GST'); u = u.split('GSTIN').pop().replace(/[^A-Z0-9]/g, '');
    for (let i = 0; i + 15 <= u.length; i++) {
      const raw = u.slice(i, i + 15), g = [...raw].map((c, k) => [0, 1, 7, 8, 9, 10].includes(k) ? D[c] || c : (k > 1 && k < 7) || k === 11 ? L[c] || c : k === 13 && (c === '2' || c === '7') ? 'Z' : c).join('');
      if (/^\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]$/.test(g) && [...g].filter((c, k) => c !== raw[k]).length <= (tag ? 3 : 0)) return g;
    }
  }
  return null;
}

function bill(B, lines) {
  const F = {}, txt = lines.join('\n'), m = findGstin(lines);
  if (m) { F.gstin = m; F.gstinOk = gstin(m); }
  for (const [k, p] of [['date', /(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})/], ['number', /(?:invoice|bill|बिल)\s*(?:no|number|नं|संख्या|सं)?\s*\.?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]*\d[A-Z0-9/-]*)/i], ['phone', /(?<!\d)((?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5})(?!\d)/], ['name', /(?:^|\n| {2})\s*(?:name|customer|नाम|ग्राहक)\s*[:-]\s*(.+?)(?= {2}|\n|$)/i]]) { const q = txt.match(p); if (q) F[k] = q[1].trim(); }
  for (const b of B) {
    if (b.type !== 'table' || F.items) continue;
    for (let hi = 0; hi < Math.min(3, b.rows.length); hi++) {
      const col = {};
      b.rows[hi].forEach((c, i) => { for (const k in HEAD) if (!(k in col) && HEAD[k].test(c)) { col[k] = i; break; } });
      if (!('amount' in col) || Object.keys(col).length < 3) continue;
      const it = [];
      for (const r of b.rows.slice(hi + 1)) {
        const d = {}; for (const k in col) d[k] = k === 'item' ? r[col[k]] : num(r[col[k]]);
        if (d.amount == null && d.qty == null) continue;
        if (d.qty != null && d.rate != null && d.amount != null) d.ok = Math.abs(d.qty * d.rate - d.amount) < .02 * Math.sqrt(Math.max(1, d.amount)) + .05;
        it.push(d);
      }
      if (it.length) F.items = it;
      break;
    }
  }
  for (const b of B) {
    const P = b.type === 'pair' ? b.parts : (b.rows || [[b.text]]).flatMap(r => r.flatMap(c => c.split('  ')).filter(Boolean));
    for (let i = 0; i + 1 < P.length; i++) { const v = num(P[i + 1]); if (v == null) continue; for (const [k, p] of TOT) if (p.test(P[i])) { if (!(k in F) || k === 'total') F[k] = v; break; } }
  }
  const h = B.filter(b => b.type === 'heading' || b.type === 'paragraph').slice(0, 3);
  if (h.length && (F.items || F.gstin)) F.shop = h.reduce((a, b) => b.h > a.h ? b : a).text;
  const it = (F.items || []).map(i => i.amount).filter(Boolean);
  if (it.length && F.subtotal != null) F.itemsOk = Math.abs(it.reduce((a, b) => a + b, 0) - F.subtotal) < .05 * it.length + .01;
  if (F.total != null && F.subtotal != null) F.totalOk = Math.abs(F.subtotal + (F.cgst || 0) + (F.sgst || 0) + (F.igst || 0) - (F.discount || 0) - F.total) <= 1;
  return F.items || F.gstin || (F.total != null && F.date) ? F : null;
}

function slopes(B, w, h) { // photo taken at an angle: how steep a text line is at each place on the page
  let L = B.filter(b => b.w > 4 * b.h), k = [med(L.map(b => Math.tan(b.t))), 0, 0];
  const f = (x, y) => k[0] + k[1] * (x / w - .5) + k[2] * (y / h - .5);
  if (L.length < 8) return f;
  for (let n = 0; n < 3; n++) {
    const M = [[1e-6, 0, 0, 0], [0, .02, 0, 0], [0, 0, .02, 0]]; let W = 0; for (const b of L) W += b.w;
    for (const b of L) { const v = [1, b.cx / w - .5, b.cy / h - .5], q = b.w / W; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) M[i][j] += q * v[i] * v[j]; M[i][3] += q * v[i] * Math.tan(b.t); } }
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (j !== i) { const r = M[j][i] / M[i][i]; for (let c = 0; c < 4; c++) M[j][c] -= r * M[i][c]; }
    k = M.map((r, i) => r[3] / r[i]);
    const e = L.map(b => Math.abs(Math.tan(b.t) - f(b.cx, b.cy))), lim = Math.max(.004, 2.5 * med(e)), K = L.filter((b, i) => e[i] < lim);
    if (K.length < 8 || K.length === L.length) break;
    L = K;
  }
  return f;
}

function edits(a, b) {
  let p = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) { const q = [i]; for (let j = 1; j <= b.length; j++) q.push(Math.min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0))); p = q; }
  return p[b.length];
}
function gapTo(H, x, y) { // distance outside a convex outline, 0 inside
  let inside = true, d = 1e9; const n = H.length; let sg = 0;
  for (let i = 0; i < n; i++) {
    const [ax, ay] = H[i], [bx, by] = H[(i + 1) % n], c = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    if (c) { if (sg && Math.sign(c) !== sg) inside = false; sg = sg || Math.sign(c); }
    const l = (bx - ax) ** 2 + (by - ay) ** 2 || 1, k = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / l)); d = Math.min(d, Math.hypot(x - ax - k * (bx - ax), y - ay - k * (by - ay)));
  }
  return inside ? 0 : d;
}
function decor(S) { // a brand name printed all over a cover or background: the same word many times, spread both ways
  const n = S.map(g => g.text.replace(/[^\p{L}\p{N}\p{M}_]/gu, '').toLowerCase()), used = new Set(), out = new Set();
  n.forEach((t, i) => {
    if (t.length < 5 || used.has(i)) return;
    const k = n.map((u, j) => j).filter(j => !used.has(j) && Math.abs(n[j].length - t.length) < 4 && edits(t, n[j]) <= .34 * Math.max(t.length, n[j].length)); k.forEach(j => used.add(j));
    if (k.length < 6) return;
    const w = med(k.map(j => S[j].b.w)), h = med(k.map(j => S[j].b.h)), spread = (v, d) => { v.sort((a, b) => a - b); return 1 + v.slice(1).filter((x, i) => x - v[i] > d).length; };
    if (spread(k.map(j => S[j].b.cx), .3 * w) < 3 || spread(k.map(j => S[j].b.cy), .5 * h) < 3) return;
    const H = hull(k.flatMap(j => { const b = S[j].b, c = Math.cos(b.t), q = Math.sin(b.t); return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => [b.cx + x * b.w / 2 * c - y * b.h / 2 * q, b.cy + x * b.w / 2 * q + y * b.h / 2 * c]); })); k.forEach(j => out.add(j));
    S.forEach((g, j) => { if (out.has(j)) return; const d = gapTo(H, g.b.cx, g.b.cy); if (d < 1.5 * w && (n[j].length < 3 || (n[j].length < 9 && d < .3 * w && !/^\d+$/.test(n[j])))) out.add(j); });
  });
  return out;
}
function lean(S) { // the tilt at which the pieces fall into the clearest rows
  if (S.length < 6) return 0;
  const h = med(S.map(g => g.b.h)), W = S.filter(g => g.b.w > 2.2 * g.b.h).map(g => g.b.t * 180 / Math.PI), a0 = W.length ? med(W) : 0; let best = [-1, 0];
  for (let a = -15; a <= 15; a += .5) {
    const t = a * Math.PI / 180, v = S.map(g => g.b.cy * Math.cos(t) - g.b.cx * Math.sin(t)); let c = 0;
    for (const x of v) for (const y of v) c += Math.exp(-(((x - y) / (.22 * h)) ** 2));
    c = c / v.length * Math.exp(-(((a - a0) / 6) ** 2)); if (c > best[0]) best = [c, a];
  }
  return best[1] * Math.PI / 180;
}

// handwritten shop bills without printed columns (same as src/handbill.py): quantity x rate = amount shows which number is which.
// A number is only corrected when the others prove it, and a total is only called right when it matches
const DIG = { o: '0', O: '0', D: '0', Q: '0', l: '1', I: '1', i: '1', '|': '1', a: '3', y: '4', s: '5', S: '5', b: '6', g: '9', z: '2', Z: '2', B: '8', T: '7' }, dig = t => t.replace(/./gu, c => DIG[c] || c), hin = t => t.replace(/[०-९]/g, c => String(c.charCodeAt(0) - 0x966));
const UNIT = { p: 'P', pc: 'Pc', pcs: 'Pcs', kg: 'Kg', mtr: 'Mtr', mt: 'Mtr', ltr: 'Ltr', doz: 'Doz', dz: 'Doz', box: 'Box', set: 'Set', nos: 'Nos', pkt: 'Pkt', bag: 'Bag', gm: 'Gm' };
const HEADS = /\b(qty|quantity|rate|price|amount|amt|particulars?|description|item|hsn|total)\b|मात्रा|दर|राशि|विवरण|मूल्य|रकम/gi, bare = t => t.replace(/[^\p{L}\p{N}_]/gu, ''), num0 = /\d/;
function value(t) {
  t = hin(t.trim()).replace(/^(rs\.?|₹)\s*/i, '').replace(/\s*(?<=\d)(\/-|\/=|-\/|=|[1l|]-|\/|-)$/, '');
  const L = (t.match(/\p{L}/gu) || []).length; if (num0.test(t) && L && (t.match(/\d/g) || []).length >= 2 * L) t = dig(t);
  if (/\d\s?[.=\-–]\s?00$/.test(t)) t = t.replace(/\s?[.=\-–]\s?00$/, '');
  if (/^\d{1,3}([.,]\d{2,3})*[.,]\d{3}$/.test(t)) return +t.replace(/\D/g, '');
  t = t.replace(/,/g, ''); return /^\d{1,9}(\.\d{1,2})?$/.test(t) ? +t : null;
}
const show = v => v === Math.trunc(v) ? String(v) : v.toFixed(2);
function size(t) {
  const C = '[\\p{L}\\p{N}_]', m = t.match(new RegExp(`^(${C}{2})\\s*[/\\-–xX×|]\\s*(${C}{2})$`, 'u')), c = m ? [m[1], m[2]] : new RegExp(`^${C}{4}$`, 'u').test(t) ? [t.slice(0, 2), t.slice(2)] : new RegExp(`^${C}{2}[1lI7]${C}{2}$`, 'u').test(t) ? [t.slice(0, 2), t.slice(3)] : null;
  if (!c) return null; const [a, b] = c.map(dig);
  if (!m && t.length === 4 && (!/^\d+$/.test(a + b) || a % 2 || b % 2)) return null; // 4753 is a design number, 2832 a size
  return /^\d+$/.test(a) && /^\d+$/.test(b) && +a >= 14 && +a < +b && +b <= 60 && b - a <= 14 ? a + '/' + b : null;
}
function solve(tok, amount) { // [cost, quantity, rate, amount, where quantity, where rate]
  const N = []; tok.forEach((t, i) => {
    const c = (num0.test(t) ? dig(t) : '').replace(/[^\d/.]/g, ''), d = c.replace(/\D/g, ''); let v = value(t);
    if (v === null && d && bare(t).length <= 5) N.push([value(d), c, i, i, .5]); else if (v !== null) N.push([v, t.replace(/,/g, ''), i, i, 0]);
    if (i + 1 < tok.length && /^\d+$/.test(t) && /^\d+$/.test(tok[i + 1]) && t.length + tok[i + 1].length <= 4) N.push([+(t + tok[i + 1]), t + tok[i + 1], i, i + 1, .3]);
  });
  const a0 = value(amount), z = tok.length - 1; if (!a0) return null; let best = null, e;
  const offer = (cost, q, r, a, x, y) => { if (q >= 1 && r >= 1 && (!best || cost < best[0])) best = [cost, q, r, a, x, y]; }, close = (v, t) => { const s = show(v); e = edits(s, t); return e <= (s.length < 5 ? 1 : 2) && s.length > 1; };
  N.forEach(([q, qs, i, i2, qc], n) => N.slice(n + 1).forEach(([r, rs, j, j2, rc]) => {
    if (j <= i2 || r === null || q === null) return; const near = .02 * i + .01 * (z - j2);
    for (const [a, ac] of [[a0, 0], [a0 * 10, .9]]) {
      const base = ac + near;
      if (Math.abs(q * r - a) < .01) { offer(base + qc + rc, q, r, a, [i, i2], [j, j2]); continue; }
      if (r && a % r === 0 && a / r < 5000 && close(a / r, qs)) offer(base + e + rc, a / r, r, a, [i, i2], [j, j2]);
      if (q && !qc && a % q === 0 && close(a / q, rs)) offer(base + e, q, a / q, a, [i, i2], [j, j2]);
    }
    if (!qc && !rc && q >= 2 && r >= 5 && (e = edits(show(q * r), show(a0))) <= 2 && show(q * r).length >= 4) offer(1 + e + near, q, r, q * r, [i, i2], [j, j2]);
  }));
  if (!best) for (const [v, , j, j2, vc] of N) { // one number is unreadable or missing, but the division comes out even: hardly ever by chance
    const q = v ? a0 / v : 0; if (vc || v < 12 || q !== Math.trunc(q) || q < 1 || q > 9999) continue;
    const early = []; for (let i = 0; i < j; i++) if (!(i === 0 && /^[^\p{L}\p{N}_]*[\p{L}\p{N}_]{1,2}[^\p{L}\p{N}_]+$/u.test(tok[i]))) early.push(i);
    if (v >= 30 && j >= tok.length - 2 && early.length) {
      let i = early.find(i => i + 1 < tok.length && UNIT[bare(tok[i + 1]).toLowerCase()]);
      if (i === undefined) i = early.find(i => (num0.test(tok[i]) && size(tok[i]) === null) || bare(tok[i]).length <= 3);
      if (i !== undefined && q < 1000) offer(2.2, q, v, a0, [i, i], [j, j2]);
    } else if (N.length === 1) offer(2.6, v, q, a0, [j, j2], [tok.length, tok.length - 1]);
  }
  return best && best[0] < 3.2 ? best : null;
}
function bestOf(t) { // the amount may be cut in two, or stuck to the rate
  t = t.slice(); while (t.length && !num0.test(t[t.length - 1]) && t[t.length - 1].length <= 3) t.pop();
  if (t.length < 2) return null;
  const n = t.length, end = t[n - 1], head = t.slice(0, -1), H = [[head, end, 0]], v = value(end);
  if (n > 3 && /^[\d,]{1,4}$/.test(t[n - 2]) && /^[\d,]{2,4}(\.\d\d)?(\/-|\/=|=)?$/.test(end)) H.push([t.slice(0, -2), t[n - 2] + end, .4]);
  const seen = head.filter((x, i) => value(x) !== null && size(x) === null && !(i === 0 && /[^\p{L}\p{N}_]$/u.test(x))).length;
  if (v && v === Math.trunc(v) && show(v).length >= 4 && seen < 2) { const d = show(v); for (let c = 1; c < d.length - 1; c++) if (d[c] !== '0' && d.length - c >= c) H.push([[...head, d.slice(0, c)], d.slice(c), .5]); }
  for (let i = 0; i < head.length; i++) { const z = head[i].match(/^(\d{1,4})\/(\d{2,3})$/); if (z && size(head[i]) === null) H.push([[...head.slice(0, i), z[1], '1' + z[2], ...head.slice(i + 1)], end, .25]); } // 140/15 for 140 115: a 1 taken for a slash
  let best = null;
  for (const [tok, am, c] of H) { if (tok.length < 2) continue; const q = solve(tok, am); if (q && (!best || q[0] + c < best[1][0])) best = [tok, [q[0] + c, ...q.slice(1)]]; }
  return best;
}
function guess(tok, a) { // a row whose sum does not work out is still shown, as it was read
  const v = tok.map(value), n = v.map((x, i) => i).filter(i => v[i] !== null); if (!n.length) return [99, null, null, a, [-1, -1], [-1, -2]];
  const q = n.length > 1 && n[0] === 0 && v[0] <= 30 ? n[1] : n[0], r = n[n.length - 1];
  return [99, v[q], r > q ? v[r] : null, a, [q, q], r > q ? [r, r] : [-1, -2]];
}
// tables on printed forms: when quantity x rate = amount only just fails in a row and exactly one small change makes it right, that change is made (same as prove() in src/handbill.py)
const HEAD3 = /\b(qty|quantity|rate|amount|price|total|pcs)\b|मात्रा|दर|रकम|राशि/i;
function fixes(t) {
  const s = hin(t.trim()), o = [], m = s.match(/^(\d[\d,]*0|\d{1,3}5)[1lI|]([.\-_=,]*)$/);
  if (m) o.push([m[1] + '/-', +m[1].replace(/,/g, '')]);
  if (num0.test(s) && /^[\dGODoQlISsBbZz]+$/.test(s) && /\D/.test(s)) { const d = dig(s.replace(/G/g, '0')); if (/^\d+$/.test(d)) o.push([d, +d]); }
  if (/^\d{2,6}$/.test(s)) { o.push([s + '0', +(s + '0')]); if (s.endsWith('0')) o.push([s + '00', +(s + '00')]); }
  return o;
}
const filled = T => T.some(r => r.filter(c => value(String(c)) !== null).length >= 2); // at least one row of numbers, not only the printed heading
function prove(T) {
  if (T.length < 2) return T;
  const W = T.map(r => r.flatMap((x, c) => String(x).split(/\s+/).filter(Boolean).map((w, k) => [c, k, w]))), plain = w => value(hin(w).replace(/(?<=\d)(pcs?|p|mtr|kg)?\.?$/i, ''));
  const good = (a, b, c) => a && b && c && a >= 2 && b >= 5 && Math.abs(a * b - c) < .01;
  if (!HEAD3.test(T.slice(0, 8).flat().join(' ')) && !W.some(w => w.some((_, i) => i + 2 < w.length && good(...[0, 1, 2].map(j => plain(w[i + j][2])))))) return T;
  T.forEach((r, n) => {
    const w = W[n]; let i = 0;
    while (i + 2 < w.length) {
      const v = [0, 1, 2].map(j => plain(w[i + j][2])), [q, m, a] = v; if (good(q, m, a)) { i += 3; continue; }
      let o = []; for (const j of [0, 1, 2]) for (const [s, x] of fixes(w[i + j][2])) if ((j > 0 || !s.endsWith('/-')) && good(...v.map((y, k) => k === j ? x : y))) o.push([j, s]);
      if (q && a && m && !o.length && a % q === 0 && a / q >= 20 && show(a / q).length >= 3 && edits(show(a / q), show(m)) === 1 && show(a / q).length === show(m).length) o = [[1, show(a / q)]];
      if (o.length === 1 && Math.max(q || 0, 2) < 10000) { const [j, s] = o[0], [c, k] = w[i + j], x = String(r[c]).split(/\s+/).filter(Boolean); x[k] = s; r[c] = x.join(' '); w[i + j] = [c, k, s]; i += 3; } else i++;
    }
  });
  return T;
}
function handbill(R) {
  let P = []; const open_ = [], txt = r => r.map(g => g.text).join(' '), words_ = r => hin(txt(r)).replace(/(?<![\p{L}\p{N}_/])(\d[\doO]{0,3})(pcs?|p|kgs?|mtr?|ltr|doz|dz|box|set|nos|pkt|bag|gm)(?!\p{L})/giu, '$1 $2 ').replace(/(\p{L}{2,})(\d{2,})(?=\s|$)/gu, '$1 $2').split(/\s+/).filter(Boolean);
  let skip = -1; const join = new Map(), one = [], parts = r => txt(r).split(/\s+/).filter(Boolean);
  R.forEach((r, k) => {
    if (!r.length || k === skip) return; const t = words_(r); if (t.length < 2) return;
    const end = r[r.length - 1].text, last = value(end) !== null, am = last ? end : t[t.length - 1]; let s = bestOf(t);
    if (k + 1 < R.length && (!s || s[1][0] >= .3) && t.length >= 3 && words_(R[k + 1]).length <= 3) { // the amount was written a little lower and landed in a row of its own
      const u = bestOf([...t, ...words_(R[k + 1])]); if (u && u[1][0] < .3 && u[1][3] >= 100) { s = u; skip = k + 1; join.set(k, k + 1); }
    }
    if (r.length < 2 && !join.has(k) && !(s && s[1][0] < 1.3 && t.length >= 4)) return; // a whole row in one piece must work out by itself
    if (s) { P.push([k, s[0], s[1]]); one.push(value(am)); } else { const tok = last ? words_(r.slice(0, -1)) : t.slice(0, -1); if ((value(am) || 0) >= 100 && tok.length >= 2) open_.push([k, tok, guess(tok, value(am))]); }
  });
  while (P.length > 1 && one[one.length - 1] && Math.abs(one[one.length - 1] - P.slice(0, -1).reduce((a, p) => a + p[2][3], 0)) < .01) { P.pop(); one.pop(); } // this is the total line, not an item
  if (!P.length) return null;
  const first = P[0][0], stopP = P[P.length - 1][0], cand = R.slice(first, stopP + 1).filter(r => r.length >= 2 && (value(r[r.length - 1].text) || 0) >= 100 && parts(r).length >= 3).length;
  if (P.length < .6 * cand) return null;
  if (P.length === 1) { // one item only: it must work out exactly and its amount must be written again below as the total
    const a = P[0][2][3], e = join.has(first) ? join.get(first) : first, head = new Set(R.slice(Math.max(0, first - 5), first).flat().flatMap(g => [...g.text.matchAll(new RegExp(HEAD3, 'gi'))].map(m => (m[1] || '').toLowerCase()))).size >= 2 || (a >= 1000 && /^[^\p{L}\p{N}_]*1\s*[).:\]]\s*\S/u.test(R[first].map(g => g.text).join(' '))); // or it stands under a printed heading, or was numbered 1)
    if (P[0][2][0] >= .3 || a < 100 || !head && !R.slice(e + 1).some(r => parts(r).some(w => value(w) === a))) return null;
  }
  P = [...P, ...open_.filter(o => o[0] > first && o[0] < stopP)].sort((a, b) => a[0] - b[0]);
  let done = [], cur = [], shut = null; const at = new Map(P.map(p => [p[0], p])), used = new Set(join.values());
  for (let k = first; k < Math.min(R.length, stopP + 7); k++) { // items end where their written sum stands; discounts, tax and parcel lines follow it, or a second bill on the same page
    if (used.has(k)) continue; const t = cur.reduce((a, p) => a + p[2][3], 0);
    if (cur.length > 1 && [...parts(R[k]), ...R[k].map(g => g.text)].some(w => value(w) === t)) { done = [...done, ...cur]; cur = []; shut = k; } else if (at.has(k)) cur.push(at.get(k));
  }
  const closed = done.length > 0; if (closed) P = done;
  const lastP = P[P.length - 1][0], stop0 = join.has(lastP) ? join.get(lastP) : lastP;
  const rows_ = P.map(([, tok, [c, q, rt, a, x, y]], n) => {
    let sz = '', un = ''; const it = [];
    tok.forEach((w, i) => {
      if ((x[0] <= i && i <= x[1]) || (y[0] <= i && i <= y[1]) || (i === 0 && x[0] > 0 && /^[^\p{L}\p{N}_]*([\dSsIilO]{1,2}|[\p{L}\p{N}_])[^\p{L}\p{N}_]*$/u.test(w)) || !bare(w)) return;
      const z = !sz && !it.length ? size(w) : null, u = UNIT[bare(w).toLowerCase()];
      if (z) sz = z; else if (u && !un && i === x[1] + 1) un = u; else if (!(i === x[1] + 1 && bare(w).length <= 1)) it.push(w);
    });
    return [String(n + 1), q === null ? '' : show(q), un, sz, it.join(' '), rt === null ? '' : show(rt), show(a), c];
  });
  const add = k => rows_.reduce((a, r) => a + (+r[k] || 0), 0), top = Math.max(...rows_.map(r => +r[6])); let S = add(6), last = stop0;
  const low = R.slice(last + 1, last + 5).flat().map(g => value(g.text)).filter(v => v && v >= top);
  if (!closed && low.length && !low.includes(S) && !low.some(v => v * 10 === S)) { // the written total disagrees: is there exactly one row whose change makes everything fit?
    const fit = [], near = (v, raw) => { const s = show(v); return raw.some(t => edits(s, t) <= (s.length < 3 ? 0 : 1)); };
    for (const v of low) rows_.forEach((r, i) => {
      const [, tok, q] = P[i], a = +r[6] + v - S, rt = +r[5] || 0, raw = tok.filter(t => num0.test(t)).map(t => dig(t).replace(/\D/g, ''));
      if (q[0] < .3) return; // this row already multiplies out exactly as read: never touch it
      if (a <= 0 || (edits(show(a), show(+r[6])) > 2 && q[0] < 99)) return;
      if (rt && a % rt === 0 && near(a / rt, raw)) fit.push([r, show(a / rt), r[5], a]); else if (+r[1] && a % +r[1] === 0 && near(a / +r[1], raw)) fit.push([r, r[1], show(a / +r[1]), a]);
    });
    if (fit.length === 1) { const [r, q, rt, a] = fit[0]; r[1] = q; r[5] = rt; r[6] = show(a); r[7] = 1; S = add(6); }
  }
  const Q = add(1); let total = closed ? S : null, other = false, end = closed ? shut : last; const from = end;
  for (let k = from + 1; k < Math.min(R.length, from + 5); k++) for (const w of [...R[k].map(g => g.text), ...R[k].map(g => g.text.trim()).filter(t => t.includes(' ')).map(t => t.split(/\s+/).pop())]) {
    const v = value(w); if (!v) continue; const e = edits(show(v), show(S));
    if (v === S || v * 10 === S || (e <= 1 && show(S).length >= 5 && rows_.every(r => r[7] < .85))) { total = S; end = Math.max(end, k); }
    else if (e <= 2 && show(S).length >= 4) { end = Math.max(end, k); other = true; } else if (Math.abs(v - Q) < .01) end = Math.max(end, k); else if (v > top) other = true;
  }
  const H = ['No', 'Qty', 'Unit', 'Size', 'Item', 'Rate', 'Amount'], use = H.map((_, j) => j).filter(j => rows_.some(r => r[j])), T = [use.map(j => H[j]), ...rows_.map(r => use.map(j => r[j]))], f = use.map(() => ''); f[T[0].indexOf('Qty')] = show(Q); f[f.length - 1] = show(S); f[0] = 'Total'; T.push(f);
  return { rows: T, first, last: end, total, sum: S, pieces: Q, fixed: rows_.filter(r => r[7] >= .85 && r[7] < 99).length, loose: rows_.filter(r => r[7] === 99).length, other: total === null && other };
}

function flatten(S) { // rows of a photo often lean or bend a little: take out the lean and the bend that make the rows sharpest
  if (S.length < 12) return;
  const x = S.map(g => (g.x0 + g.x1) / 2), hi = Math.max(...x), lo = Math.min(...x), half = Math.max(1, (hi - lo) / 2), h = med(S.map(g => g.h)), u = x.map(v => (v - (hi + lo) / 2) / half), y = S.map(g => g.cy / h), n = S.length, A = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (Math.abs(u[i] - u[j]) > .25 && Math.abs(y[i] - y[j]) < 6.5) A.push([y[i] - y[j], u[i] - u[j], u[i] * u[i] - u[j] * u[j]]);
  const score = (p, c) => { let q = 0; for (const [dy, du, dq] of A) { const d = (dy - p * du - c * dq) / .16; if (d < 3 && d > -3) q += Math.exp(-d * d); } return 2 * q; };
  let best = [score(0, 0) * 1.06 + 1, 0, 0]; const go = (P, C) => { for (const p of P) for (const c of C) { const q = score(p, c) * Math.exp(-((p / 1.1) ** 2) - (c / .9) ** 2); if (q > best[0]) best = [q, p, c]; } }, range = (a, b, d) => { const o = []; for (let v = a; v <= b + 1e-9; v += d) o.push(v); return o; };
  go(range(-2.4, 2.4, .12), range(-.9, .9, .15)); const [, p0, c0] = best; go(range(p0 - .12, p0 + .12, .03), range(c0 - .12, c0 + .12, .04));
  if (!best[1] && !best[2]) return;
  S.forEach((g, i) => { g.no = i; }); const key = () => rows(S).map(r => r.map(g => g.no).sort((a, b) => a - b).join()).sort().join(';'), k = key(), V = u.map(v => (best[1] * v + best[2] * v * v) * h); S.forEach((g, i) => { g.cy -= V[i]; });
  if (key() === k) S.forEach((g, i) => { g.cy += V[i]; }); // the same rows as before: leave the page as it was, or two short notes could swap places
}

function billRows(S) { // rows and the handwritten bill in them; when its sums do not work out, small leans of the page are tried and the one that proves more of the bill is kept
  const good = h => h ? [h.total !== null, h.rows.length - 2 - h.loose - h.fixed] : [false, 0];
  let RR = rows(S), h = handbill(RR), best = good(h); const n = h ? h.rows.length : 0; if (best[0] || S.length < 4) return [RR, h];
  const x = S.map(g => (g.x0 + g.x1) / 2), a = Math.min(...x), b = Math.max(...x), H = med(S.map(g => g.h)), y = S.map(g => g.cy); let keep = y;
  for (const l of [-.3, .3, -.6, .6, -.9, .9, -1.3, 1.3]) {
    S.forEach((g, i) => { g.cy = y[i] - l * H * (x[i] - (a + b) / 2) / Math.max(1, (b - a) / 2); });
    const R2 = rows(S), h2 = handbill(R2), q = good(h2); if (q[1] >= best[1] && (q[0] > best[0] || q[0] === best[0] && q[1] > best[1]) && (q[0] || h2.rows.length >= n)) { best = q; RR = R2; h = h2; keep = S.map(g => g.cy); }
    if (best[0]) break;
  }
  S.forEach((g, i) => { g.cy = keep[i]; });
  return [RR, h];
}
async function scan(im, model) {
  const t0 = performance.now(), turned = b => b.h > 1.6 * b.w, long = B => { const L = B.filter(b => b.w > 2.5 * b.h); return L.length ? L : B; };
  let q = 0, B = await detect(im);
  if (!B.length) return { blocks: [], text: '', unsure: [], ms: performance.now() - t0, turned: 0, lines: 0 };
  const L0 = B.filter(b => Math.max(b.w, b.h) > 2.5 * Math.min(b.w, b.h));
  if (L0.filter(turned).length > .6 * L0.length && L0.length) { im = turn(im, 1); q = 1; B = await detect(im); }
  let up = 0, dn = 0, tried = 0;
  for (const b of long(B).sort((a, c) => c.w - a.w).slice(0, 5)) {
    const m = PARTNER[model] || model; up += (await read(im, b, m, false)).conf; dn += (await read(im, b, m, true)).conf; if (++tried > 1 && up > dn * 1.25) break; // clearly the right way up
  }
  if (dn > up * 1.08) { im = turn(im, 2); q = (q + 2) % 4; B = await detect(im); }
  let t = med(B.filter(b => b.w > 3 * b.h).map(b => b.t));
  if (Math.abs(t) > .0105) { im = level(im, t); B = await detect(im); t = med(B.filter(b => b.w > 3 * b.h).map(b => b.t)); }
  let slope, S, unsure, lost, ignored = 0;
  for (let again = 0; again < 2; again++) {
  slope = slopes(B, im.w, im.h); S = []; unsure = []; lost = 0;
  B.sort((a, b) => a.cy - b.cy);
  const seg = (b, r) => { const x = b.cx, y = b.cy - slope((b.cx + im.w / 2) / 2, b.cy) * (b.cx - im.w / 2); return { x0: x - b.w / 2, x1: x + b.w / 2, cy: y, h: b.h, text: tidy(r.text), conf: r.conf, b, un: r.unsure }; };
  let L = null;
  if (PARTNER[model]) { // find a pattern in the background, and the true tilt, before the slow reading
    L = B.map(b => strip(im, b, false)); const G = await share(L, PARTNER[model]); L.forEach((s, i) => { s.q = G[i].q; }); const S1 = G.map((r, i) => r.text && r.conf > .3 ? seg(B[i], r) : null).filter(Boolean), D = decor(S1), gone = new Set([...D].map(j => S1[j].b));
    if (D.size) {
      ignored = D.size; const a = again ? 0 : lean(S1.filter((_, j) => !D.has(j)));
      if (Math.abs(a) >= .0175) { im = level(im, a); B = await detect(im); continue; }
      L = L.filter((_, i) => !gone.has(B[i])); B = B.filter(b => !gone.has(b));
    }
  }
  const got = await share(L || B.map(b => strip(im, b, false)), model, true);
  for (let i = 0; i < B.length; i++) {
    const b = B[i], r = got[i];
    if (!(r.text && r.conf > .3) && b.w > 5 * b.h) lost++;
    if (r.text && r.conf > .3) S.push(seg(b, r));
  }
  const D = decor(S); S = S.filter((_, j) => !D.has(j));
  if (!D.size) break; ignored += D.size; if (again || L) break;
  const a = lean(S); if (Math.abs(a) < .0175) break; // the pattern may have fooled the straightening
  im = level(im, a); B = await detect(im);
  }
  S.forEach(g => unsure.push(...g.un)); flatten(S);
  let blocks = S.length ? layout(S) : []; blocks.forEach(b => b.type === 'table' && prove(b.rows)); const [RR, hb] = !S.length ? [[], null] : blocks.some(b => b.type === 'table' && (b.rows.slice(0, 3).flat().join(' ').match(HEADS) || []).length >= 2 && filled(b.rows)) ? [rows(S), null] : billRows(S), L = S.length ? rows(S).map(r => r.map(g => g.text).join('  ')) : [];
  if (hb) {
    const q = RR.slice(hb.first, hb.last + 1).flat(), y0 = Math.min(...q.map(g => g.cy - g.h / 2)), y1 = Math.max(...q.map(g => g.cy + g.h / 2)), mid = b => b.y1 === undefined ? b.y + 1 : (b.y + b.y1) / 2;
    const t = { type: 'table', rows: hb.rows, y: y0, y1, handbill: true, sumsOk: hb.total !== null, sum: hb.sum, fixed: hb.fixed, loose: hb.loose }; blocks = [...blocks.filter(b => mid(b) < y0), t, ...blocks.filter(b => mid(b) > y1)];
  }
  const F = bill(blocks, L); if (hb && F) { delete F.total; if (hb.total !== null) { F.total = hb.total; F.itemsOk = true; } else if (hb.other) F.itemsOk = false; if (F.items) F.items = F.items.filter(x => x.item || x.rate); }
  return { blocks, text: L.join('\n'), bill: F, ignored, unsure: [...new Set(unsure)], turned: q, lines: S.length, lost, ms: performance.now() - t0 };
}

let line = Promise.resolve();
if (HELPER) onmessage = e => { line = line.then(async () => { // one job after the other
  const { lend: name, b, ask: k, s, model, run, o, P } = e.data;
  try {
    if (name) { await lists(); for (const q of Object.keys(store)) if (!e.data.keep.includes(q)) { await store[q].release?.(); delete store[q]; } store[name] = await ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }); postMessage({ up: name }); }
    else if (run) { const z = (await store[run].run({ x: new ort.Tensor('float32', o, [1, 1, 48, P]) })).p; postMessage({ ask: k, r: { data: z.data, dims: [...z.dims] } }); }
    else postMessage({ ask: k, r: await readStrip(s, model) });
  } catch { postMessage({ fail: true }); }
}); };
else onmessage = async e => {
  const { id, w, h, buf, model } = e.data; if (e.data.light) light = true; // little memory: one worker only
  try {
    await lists(); await session('det'); for (const m of team(model)) await session(m, team(model));
    say('ready', {});
    say('done', { id, result: await scan({ w, h, d: new Uint8ClampedArray(buf) }, model) });
  } catch (x) { say('error', { id, message: String(x && x.message || x) }); }
};
