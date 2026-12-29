#!/usr/bin/env python3
"""Mini Pini labelling tool. Needs Python 3 and Pillow (pip install pillow).

  python3 work.py take NAME 3    take the next 3 free batches and draw their sheets (NAME: any name for the worker)
  python3 work.py check BATCH    check the answers of one or more batches, e.g. check 12 13 14
  python3 work.py unsure NAME    second round: collect the unsure lines and draw them on sheets, up to 6 sheets at a time
  python3 work.py checkfix ROUND check the corrections of a second-round set, e.g. checkfix 3
  python3 work.py status         how much is done
  python3 work.py export         put all answers in answers.zip
"""
import sys, os, json, gzip, io, glob, re, zipfile, time, difflib
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D)
for d in ('answers', 'fixes', 'claims', 'sheets'): os.makedirs(d, exist_ok=True)
IX = json.load(gzip.open('pack/index.json.gz'))      # sheets: [kind, [[file, offset, length, w, h], ...]]
S = IX['sheets']; PER = IX['per_batch']; OLD = IX.get('more', len(S)); NO = (OLD + PER - 1) // PER; NB = NO + (len(S) - OLD + PER - 1) // PER
KIND = {'office': 'English handwriting from old office scans', 'photo': 'English handwriting from phone photos', 'hindi': 'Hindi words (a few are English or numbers)', 'line_hi': 'whole lines of Hindi handwriting', 'line_en': 'whole lines of English handwriting'}
sheets_of = lambda b: range((b - 1) * PER + 1, min(b * PER, OLD) + 1) if b <= NO else range(OLD + (b - NO - 1) * PER + 1, min(OLD + (b - NO) * PER, len(S)) + 1)   # sheets added later start a batch of their own

def picture(p):
    from PIL import Image
    with open(f'pack/{p[0]}', 'rb') as f: f.seek(p[1]); return Image.open(io.BytesIO(f.read(p[2]))).convert('L')

def draw(items, out, W, H):
    """items: [(number, picture place)]; several short pictures share a row"""
    from PIL import Image, ImageDraw, ImageFont
    try: font = ImageFont.load_default(22)
    except TypeError: font = ImageFont.load_default()
    lab = 46; gap = 26; rows = []; row = []; x = 0; prepared = []
    for n, p in items:
        im = picture(p); s = min(H / im.height, (W - lab) / im.width, 2.5); im = im.resize((max(8, round(im.width * s)), max(8, round(im.height * s))), Image.LANCZOS)
        if row and x + lab + im.width > W: rows.append(row); row = []; x = 0
        row.append((x, n, im)); x += lab + im.width + gap
    rows.append(row); c = Image.new('L', (W, len(rows) * (H + 16) + 4), 255); d = ImageDraw.Draw(c)
    for k, row in enumerate(rows):
        y = k * (H + 16) + 8
        for x, n, im in row: d.text((x + 2, y + H // 2 - 12), str(n), fill=0, font=font); c.paste(im, (x + lab, y + (H - im.height) // 2))
        d.line((0, y + H + 7, W, y + H + 7), fill=205)
    c.save(out)

def read(f):
    """answers of one sheet -> {number: (flag, text)}, [problems]"""
    A = {}; bad = []
    for l in open(f, encoding='utf8'):
        l = l.rstrip('\n')
        if not l.strip(): continue
        m = re.match(r'\s*(\d+)\s*\|\s*(ok|\?|x)\s*\|(.*)$', l)
        if not m: bad.append(f'cannot read this row: {l[:60]}'); continue
        n = int(m[1]); t = m[3].strip()
        if n in A: bad.append(f'number {n} is there twice')
        if m[2] == 'ok' and not t: bad.append(f'number {n} is ok but has no text')
        A[n] = (m[2], t)
    return A, bad

def missing(A, want): 
    w = set(want); r = []
    if w - set(A): r.append('missing numbers: ' + ' '.join(map(str, sorted(w - set(A)))))
    if set(A) - w: r.append('numbers that are not on the sheet: ' + ' '.join(map(str, sorted(set(A) - w))))
    return r

def claim(kind, n, who):
    try: fd = os.open(f'claims/{kind}{n:04d}', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: return False
    os.write(fd, who.encode()); os.close(fd); return True

sheet_done = lambda s: os.path.exists(f'answers/s{s:04d}.txt')

def take(who, many=1):
    got = 0
    for b in range(1, NB + 1):
        todo = [s for s in sheets_of(b) if not sheet_done(s)]
        mine = os.path.exists(f'claims/b{b:04d}') and open(f'claims/b{b:04d}').read() == who
        if todo and (mine or claim('b', b, who)):
            for s in todo: draw([(i + 1, p) for i, p in enumerate(S[s - 1][1])], f'sheets/s{s:04d}.png', 1500, 52)
            print(f'Batch {b} of {NB}. Look at each picture, then write one answer file per picture:')
            for s in todo:
                k, I = S[s - 1]; f = f'sheets/s{s:04d}.png'; print(f'  {D}/{f}  ->  {D}/answers/s{s:04d}.txt   numbers 1 to {len(I)}, {KIND[k]}')
            print(f'Then run: python3 work.py check {b}'); got += 1
            if got >= many: return
    if not got: print('ALL BATCHES ARE TAKEN. Run: python3 work.py status')

def check(b):
    ok = True
    for s in sheets_of(b):
        if not sheet_done(s): print(f'answers/s{s:04d}.txt is not there yet'); ok = False; continue
        A, bad = read(f'answers/s{s:04d}.txt'); bad += missing(A, range(1, len(S[s - 1][1]) + 1))
        for x in bad: print(f's{s:04d}: {x}'); ok = False
    print('OK, this batch is complete.' if ok else 'Please repair the rows above and check again.')
    if ok:
        for s in sheets_of(b):
            if os.path.exists(f'sheets/s{s:04d}.png'): os.remove(f'sheets/s{s:04d}.png')

plain = lambda s: re.sub(r'[\W_]', '', s.lower()) or s
def doubtful():
    """[sheet, number, first reading] of every line that deserves a second look"""
    H = json.load(gzip.open('pack/hints.json.gz')); out = []
    for s in range(1, len(S) + 1):
        if not sheet_done(s): continue
        A, _ = read(f'answers/s{s:04d}.txt')
        for n, (f, t) in sorted(A.items()):
            if n > len(H[s - 1]): continue
            far = f == 'ok' and H[s - 1][n - 1] and max(difflib.SequenceMatcher(None, plain(t), plain(h)).ratio() for h in H[s - 1][n - 1]) < .4
            if f == '?' or far: out.append([s, n, t])
    return out

def in_fix():
    return {(s, n) for f in glob.glob('fixes/r*.json') for s, n, _ in json.load(open(f))}

def unsure(who):
    for f in sorted(glob.glob('fixes/r*.json')):       # an unfinished set of this worker comes first
        r = int(re.search(r'r(\d+)', f)[1]); c = f'claims/r{r:04d}'
        if not os.path.exists(f'fixes/r{r:04d}.txt') and os.path.exists(c) and open(c).read() == who: Q = json.load(open(f)); break
    else:
        old = in_fix(); Q = [q for q in doubtful() if (q[0], q[1]) not in old][:150]
        if not Q: print('NOTHING UNSURE IS LEFT.'); return
        r = 1
        while not claim('r', r, who): r += 1
        json.dump(Q, open(f'fixes/r{r:04d}.json', 'w'), ensure_ascii=False)
    print(f'Correction set {r}: {len(Q)} lines. Pictures:')
    for k in range(0, len(Q), 25):
        f = f'sheets/r{r:04d}_{k // 25 + 1}.png'; draw([(k + i + 1, S[s - 1][1][n - 1]) for i, (s, n, _) in enumerate(Q[k:k + 25])], f, 1500, 76); print(f'  {D}/{f}')
    print('First readings (often wrong, the picture decides):')
    for i, (s, n, t) in enumerate(Q): print(f'{i + 1}|{t}')
    print(f'Write all {len(Q)} answers to {D}/fixes/r{r:04d}.txt, then run: python3 work.py checkfix {r}')

def checkfix(r):
    Q = json.load(open(f'fixes/r{r:04d}.json')); f = f'fixes/r{r:04d}.txt'
    if not os.path.exists(f): print(f, 'is not there yet'); return
    A, bad = read(f); bad += missing(A, range(1, len(Q) + 1))
    for x in bad: print(x)
    print('Please repair the rows above and check again.' if bad else 'OK, this set is complete.')
    if not bad: [os.remove(g) for g in glob.glob(f'sheets/r{r:04d}_*.png')]

def status():
    n = q = x = d = 0
    for s in range(1, len(S) + 1):
        if sheet_done(s):
            A, _ = read(f'answers/s{s:04d}.txt'); d += 1; n += len(A); q += sum(f == '?' for f, _ in A.values()); x += sum(f == 'x' for f, _ in A.values())
    left = [q_ for q_ in doubtful() if (q_[0], q_[1]) not in in_fix()]
    print(f'sheets done {d} of {len(S)} | batches {NB} | lines done {n} of {sum(len(i) for _, i in S)} | unsure {q} | left out {x} | waiting for the second round {len(left)} | correction sets done {len(glob.glob("fixes/r*.txt"))}')
    old = [c for c in sorted(glob.glob('claims/b*')) if any(not sheet_done(s) for s in sheets_of(int(c[-4:]))) and time.time() - os.path.getmtime(c) > 7200]
    if old: print('taken over two hours ago and not finished (delete the file to free the batch):', ' '.join(old))

def export():
    with zipfile.ZipFile('answers.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob('answers/*.txt') + glob.glob('fixes/r*')): z.write(f)
    print(f'{D}/answers.zip', os.path.getsize('answers.zip') // 1000, 'KB')

import signal
if hasattr(signal, 'SIGPIPE'): signal.signal(signal.SIGPIPE, signal.SIG_DFL)
a = sys.argv[1:]
if not a or a[0] not in ('take', 'check', 'unsure', 'checkfix', 'status', 'export'): print(__doc__)
elif a[0] == 'take': take(a[1] if len(a) > 1 else 'one', int(a[2]) if len(a) > 2 else 1)
elif a[0] == 'unsure': unsure(a[1] if len(a) > 1 else 'one')
elif a[0] == 'check': [check(int(b)) for b in a[1:]]
elif a[0] == 'checkfix': checkfix(int(a[1]))
else: globals()[a[0]]()
