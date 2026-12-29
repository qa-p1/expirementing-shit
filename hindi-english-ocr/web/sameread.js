const fs = require('fs'), J = JSON.parse(fs.readFileSync('/tmp/claude-0/sameread.json')), B = fs.readFileSync('/tmp/claude-0/sameread.bin'), F = new Float32Array(B.buffer, B.byteOffset, B.length / 4);
const src = fs.readFileSync('web/site/worker.js', 'utf8'), W = fs.readFileSync('web/site/words.txt', 'utf8'), C = fs.readFileSync('web/site/chars.txt', 'utf8');
const f = new Function('importScripts', 'ort', 'postMessage', 'self', 'location', 'W', 'CH', src.replace('onmessage = async e =>', 'self.x = async e =>').replace('onmessage = e => { line', 'self.y = e => { line') + `;chars=[''].concat([...CH.replace(/\\n$/,'')]);{const m=new Map();for(const l of W.split('\\n')){const p=l.split(' '),v=-p[0]/2;for(let i=1;i<p.length;i++)if(!m.has(p[i]))m.set(p[i],v);}words=m;}return {store,readStrip,decode,prior}`);
const ort = { env: { wasm: {} }, Tensor: class { constructor(t, d, s) { this.data = d; this.dims = s; } } }, { store, readStrip, decode, prior } = f(() => {}, ort, () => {}, { name: '' }, { href: 'http://x/' }, W, C);
(async () => {
  let same = 0, un = 0, t = Date.now(); const bad = [];
  for (const e of J) {
    const S = k => ({ run: async () => ({ p: { data: F.subarray(e[k][0], e[k][0] + e[k][1] * e[k][2]), dims: [1, e[k][1], e[k][2]] } }) });
    const no = { run: async () => { throw Error('not needed on the desktop'); } }; store.best = e.big ? S('big') : no; store.wide = e.third ? S('third') : no; store.fast = S('small'); store.det = {};
    const P = Math.ceil((e.W + 8) / 8) * 8, r = await readStrip({ o: new Float32Array(48 * P), W: e.W, P }, J.some(e => e.third) ? 'max' : 'best').catch(() => { const [a, T, C] = e.small, d = decode(F.subarray(a, a + T * C), Math.min(T, (e.W >> 2) + 1), C); return { text: 'NOT QUICK ' + d.text + ' ' + d.wl + ' ' + d.text.split(' ').map(prior), unsure: [] }; });
    if (r.text === e.text) same++; else bad.push([r.text, e.text]); if (r.unsure.join(' ') === e.un.join(' ')) un++;
  }
  console.log('same text', same, 'of', J.length, '| same marks', un, '|', ((Date.now() - t) / J.length).toFixed(0), 'ms each'); bad.slice(0, 12).forEach(b => console.log(JSON.stringify(b)));
})();
