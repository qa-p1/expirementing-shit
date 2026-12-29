"""Mini Pini OCR: photo of a page -> text, tables, lists, headings, check boxes, bill fields, QR codes.
Only needs numpy, opencv and onnxruntime.   python minipini.py photo.jpg --out md|txt|json|csv|xlsx|pdf [--model FOLDER_OR_ONNX]"""
import sys, os, re, json, math, zlib, zipfile, io, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from ocr import Detector, crop, sess
from lexdec import Lex, odd

med = lambda x, d=0.: float(st.median(x)) if len(x) else d


# ---------------------------------------------------------------- reading one line
def isdate(d, m, y): return 1 <= int(d) <= 31 and 1 <= int(m) <= 12 and (len(y) == 2 or 1900 <= int(y) <= 2099)
def fixdate(t):
    """a line that is a date: no gaps around its marks, and a straight stroke read as 1 becomes a slash when that alone makes it a real date"""
    m = re.fullmatch(r'((?:date|dt|दिनांक|ता)\s*[.:;-]*\s*)?([\doOlI|/.\-\s]{5,16})', t.strip(), re.I | re.A)
    if not m or not re.search(r'\d', m[2]): return t
    a, b = m[1] or '', re.sub(r'\s*([/.\-|])\s*', r'\1', m[2].strip()); b = re.sub(r'(?<=\d)[oO]|[oO](?=\d)', '0', b)
    for p, s in ((r'(\d{1,2})([/.\-])(\d{1,2})[/.\-](\d{4}|\d{2})', 0), (r'(\d{1,2})(/)(\d{1,2})[1lI|]((?:19|20)\d\d)', 1), (r'(\d{1,2})[1lI|](\d{1,2})(/)((?:19|20)\d\d|\d\d)', 2), (r'(\d{1,2})(/)(\d{1,2})\s((?:19|20)\d\d)', 1)):
        q = re.fullmatch(p, b)
        if q:
            d, mo, y = (q[1], q[2], q[4]) if s == 2 else (q[1], q[3], q[4])
            if isdate(d, mo, y) and (s != 2 or a or len(y) == 4): return a + (b if s == 0 else f'{d}/{mo}/{y}')
    return t
def likely(L, y):
    """log probability of a text over all ways to place its letters in time"""
    S = 2 * len(y) + 1; e = np.zeros(S, int); e[1::2] = y; a = np.full(S, -1e9); a[0] = L[0, 0]
    if S > 1: a[1] = L[0, e[1]]
    same = np.ones(S, bool); same[2:] = (e[2:] == 0) | (e[2:] == e[:-2])
    for t in range(1, len(L)):
        b = np.logaddexp(a, np.r_[-1e9, a[:-1]]); b = np.where(same, b, np.logaddexp(b, np.r_[-1e9, -1e9, a[:-2]][:S])); a = b + L[t, e]
    return np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1]



def ink(m):
    """faint writing on light paper is made darker"""
    v = np.sort(m, axis=None); at = lambda f: float(v[int(f * (v.size - 1))]); a, b = at(.01), at(.7)
    if b - a >= 80 or at(.5) <= 90: return m
    return np.clip((m.astype(np.float32) - b) * (130 / max(b - a, 8)) + max(b, 200), 0, 255).astype(np.uint8)



class Near:
    """the words of the list that are only a letter or two away from a misread one"""
    def __init__(s, d):
        s.d = d; s.by = {}
        for w in d:
            if len(w) >= 3: s.by.setdefault((len(w), '\u0900' <= w[0] <= '\u097f'), []).append(w)
        s.m = {k: np.array([s.mask(w) for w in v], np.uint32) for k, v in s.by.items()}

    @staticmethod
    def mask(w):
        m = 0
        for c in w: m |= 1 << ((ord(c) * 7) % 31)
        return m

    def __call__(s, w, far):
        hi = '\u0900' <= w[0] <= '\u097f'; m = np.uint32(s.mask(w)); C = []
        for n in range(len(w) - far, len(w) + far + 1):
            k = (n, hi)
            if k in s.by:
                for i in np.flatnonzero(np.bitwise_count(s.m[k] ^ m) <= 2 * far):
                    x = s.by[k][i]; e = edits(w, x)
                    if e <= far: C.append((e, -s.d[x], x))
        return [x for _, _, x in sorted(C)[:24]]


SURE = .95; WIDE = 1.5; THIRD = float(os.environ.get('THIRD', 1.)); PULL = float(os.environ.get('PULL', 1.)); COST = 1.; CLEAR = .98
class Reader:
    def __init__(s, onnx, words=None, threads=2, partner=None, third=None):
        s.w3 = sess(third, threads) if third else None; s.p = sess(partner, threads) if partner else None; s.s = sess(onnx, threads); base = re.sub(r'(_int8|_fp16)?\.onnx$', '', onnx)
        s.c = [''] + list(open(base + '.chars.txt', encoding='utf8').read().rstrip('\n')); s.lex = Lex(words, .2) if words else None; s.i = {c: i for i, c in enumerate(s.c)}; s.near = Near(s.lex.d) if s.lex else None

    def decode(s, P):
        k = P.argmax(1); T = [i for i, a in enumerate(k) if a and (i == 0 or a != k[i - 1])]; g = ''.join(s.c[k[i]] for i in T); q = [float(P[i, k[i]]) for i in T]
        return g, s.lex(P, s.c) if s.lex and q and min(q) < .97 else g, T, q

    def mend(s, D, conf, Z, F):
        """a word that no list knows and that was not read clearly: the nearest known words are proposed, and the readers' own odds decide"""
        L = None
        for i, w in enumerate(D):
            c = w.strip(MARKS)
            if conf[i] > CLEAR or len(c) < 4 or not (re.fullmatch(r"[A-Za-z']+|[\u0900-\u0963\u0970-\u097f]+", c) or odd(c)) or s.lex.word(w) >= s.lex.oov: continue
            if L is None: L = [np.log(np.maximum(z, 1e-6)) for z in Z]; fit = lambda T: sum(f * likely(l, [s.i[a] for a in ' '.join(T)]) for f, l in zip(F, L)); base = fit(D)
            best = (0, w, base)
            for x in s.near(c.lower(), 1 if len(c) < 6 else 2):
                y = w.replace(c, x.upper() if 2 * sum(a.isupper() for a in c) > len(c) else x[0].upper() + x[1:] if c[0].isupper() else x, 1)
                if any(a not in s.i for a in y): continue
                v = fit(D[:i] + [y] + D[i + 1:]); g = v - base + PULL * sum(F) * (s.lex.d[x] - s.lex.word(w)) - COST
                if g > best[0]: best = (g, y, v)
            if best[1] != w: D = D[:i] + [best[1]] + D[i + 1:]; base = best[2]
        return ' '.join(D)

    def __call__(s, im, small=False, Q=None):
        """-> text, confidence, [(word, x0 share, x1 share, confidence)]. small: only the small reader, which also leaves its odds in s.q, to be given back as Q"""
        if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if im.shape[1]*48<40*im.shape[0]: n=int((56-im.shape[1]*48/im.shape[0])/2*im.shape[0]/48)+1; im=cv2.copyMakeBorder(im,0,0,n,n,cv2.BORDER_CONSTANT,value=int(np.percentile(im,85)))      # a lone mark needs paper around it
        w = max(8, min(2400, round(im.shape[1] * 48 / im.shape[0])))
        im = cv2.resize(im, (w, 48), interpolation=cv2.INTER_AREA if im.shape[0] > 48 else cv2.INTER_CUBIC)
        im = cv2.copyMakeBorder(ink(im), 0, 0, 0, (-w) % 8 + 8, cv2.BORDER_CONSTANT, value=127)
        feed = lambda m: {'x': ((m.astype(np.float32) / 255 - .5) / .5)[None, None]}; x = feed(im); n = w // 4 + 1; quick = False
        if s.p:                                        # the small reader goes first: what it is sure about is not read again
            Q = s.p.run(None, x)[0][0][:n].astype(np.float64) if Q is None else Q; g2, t2, T2, q2 = s.decode(Q); quick = small or bool(q2) and min(q2) >= SURE and (not s.lex or all(s.lex.word(z) >= s.lex.oov for z in t2.split())); s.q = Q; s.n = getattr(s, 'n', 0) + quick
        P = Q if quick else s.s.run(None, x)[0][0][:n].astype(np.float64); g, t, T, q = (g2, t2, T2, q2) if quick else s.decode(P)
        if not g.strip(): return '', 0., []
        W = []
        for m in re.finditer(r'\S+', g):
            i, j = m.start(), m.end() - 1; W.append([m.group(), max(0, T[i] - 1.5) / len(P), min(len(P), T[j] + 2.5) / len(P), min(q[i:j + 1])])
        Z = [P]; F = [1.]; C = [t, g]
        if s.w3 and not quick:                         # the second big reader sees the line stretched
            v = int(w * WIDE); m = cv2.copyMakeBorder(cv2.resize(im[:, :w], (v, 48), interpolation=cv2.INTER_LINEAR), 0, 0, 0, (-v) % 8 + 8, cv2.BORDER_CONSTANT, value=127); Z.append(s.w3.run(None, feed(m))[0][0][:v // 4 + 1].astype(np.float64)); F.append(THIRD); g3, t3, _, _ = s.decode(Z[-1]); C += [t3, g3]
        if s.p and not quick: Z.append(Q); F.append(.25 if re.search('[\u0900-\u097f]', g) else .7); C += [t2, g2]
        C = [c for c in dict.fromkeys(C) if c.strip()]
        if len(Z) > 1 and any(c != t for c in C[1:]):  # where the readers differ, all of them judge every proposal
            L = [np.log(np.maximum(z, 1e-6)) for z in Z]; t = max(C, key=lambda c: sum(f * likely(l, [s.i[a] for a in c]) for f, l in zip(F, L)) + sum(F) * .2 * sum(s.lex.word(z) for z in c.split() if s.lex))
        if s.near and PULL and len(t.split()) == len(W): t = s.mend(t.split(), [w[3] for w in W], Z, F)
        D = t.split(); E = t2.split() if s.p and not quick else None; s.doubt = {i for i in range(len(W)) if len(D) == len(W) and len(D[i]) > 1 and ((W[i][3] < .45 or W[i][3] < .65 and s.lex and s.lex.word(D[i]) < s.lex.oov) if not s.p else W[i][3] < .6 or W[i][3] < .8 and (s.lex and s.lex.word(D[i]) < s.lex.oov or E is not None and (len(E) != len(D) or E[i] != D[i])))}
        if len(D) == len(W):                           # same number of words: keep the positions, take the better spelling
            for w_, d in zip(W, D): w_[0] = d
        elif not s.p: t = g
        t = ' '.join(t.split()); f = fixdate(t)
        if f != t:
            t = f
            if ' ' not in f and W: W = [[f, W[0][1], W[-1][2], min(w_[3] for w_ in W)]]
        return t, sum(q) / len(q), W


# ---------------------------------------------------------------- making the photo straight
def find_page(im):
    """four corners of a sheet that is clearly brighter than what it lies on, else None"""
    h, w = im.shape[:2]; k = 600 / max(h, w); s = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, None, fx=k, fy=k), cv2.COLOR_BGR2LAB)[..., 0], (0, 0), 3)
    t, b = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); C = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not C: return None
    c = cv2.convexHull(max(C, key=cv2.contourArea)); A = cv2.contourArea(c) / s.size
    if not .3 < A < .97: return None
    for e in (.02, .03, .05):
        q = cv2.approxPolyDP(c, e * cv2.arcLength(c, True), True)
        if len(q) == 4: break
    else: return None
    if cv2.contourArea(q) < .9 * cv2.contourArea(c): return None
    m = np.zeros_like(s); cv2.fillConvexPoly(m, q, 1)
    if s[m == 1].mean() - s[m == 0].mean() < 35: return None
    q = q[:, 0].astype(np.float32) / k; o = q.sum(1); d = q[:, 0] - q[:, 1]
    return np.float32([q[o.argmin()], q[d.argmax()], q[o.argmax()], q[d.argmin()]])


def straighten(im, q):
    L = lambda a, b: float(np.linalg.norm(q[a] - q[b])); w, h = int(max(L(0, 1), L(3, 2))), int(max(L(0, 3), L(1, 2)))
    return cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def rotate(im, deg):
    h, w = im.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1); c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h * s + w * c), int(h * c + w * s); M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- layout
from handbill import handbill, prove, show, filled, edits
MARKS = '।,.-:;()"\'!?/|*'
HEADS = re.compile(r'(?i)\b(qty|quantity|rate|price|amount|amt|particulars?|description|item|hsn|total)\b|मात्रा|दर|राशि|विवरण|मूल्य|रकम')


class Seg:
    """one piece of text on the page"""
    def __init__(s, box, text, conf, words):
        s.box = box; P = box[3]; s.x0, s.x1 = float(P[:, 0].min()), float(P[:, 0].max()); s.y0, s.y1 = float(P[:, 1].min()), float(P[:, 1].max()); s.h = float(min(box[1])); s.cy = box[0][1]; s.text, s.conf, s.words = text, conf, words


def decor(S):
    """a brand name printed all over a cover or a background: the same word many times, spread over the picture both ways. returns the pieces to ignore"""
    n = [re.sub(r'\W', '', g.text).lower() for g in S]; used = set(); out = set()
    for i, t in enumerate(n):
        if len(t) < 5 or i in used: continue
        k = [j for j, u in enumerate(n) if j not in used and abs(len(u) - len(t)) < 4 and near_text(t, u)]; used.update(k)
        if len(k) < 6: continue
        w = med([S[j].x1 - S[j].x0 for j in k]); h = med([S[j].h for j in k]); spread = lambda v, d: 1 + sum(b - a > d for a, b in zip(sorted(v), sorted(v)[1:]))
        if spread([(S[j].x0 + S[j].x1) / 2 for j in k], .3 * w) < 3 or spread([S[j].cy for j in k], .5 * h) < 3: continue      # a column of a table repeats a word too
        H = cv2.convexHull(np.float32([p for j in k for p in S[j].box[3]])); out.update(k)
        for j, g in enumerate(S):
            if j not in out and cv2.pointPolygonTest(H, ((g.x0 + g.x1) / 2, g.cy), True) > -1.5 * w and (len(n[j]) < 3 or (len(n[j]) < 9 and cv2.pointPolygonTest(H, ((g.x0 + g.x1) / 2, g.cy), True) > -.3 * w and not n[j].isdigit())): out.add(j)
    return out


def near_text(a, b):
    """same word, give or take a third of its letters"""
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1] <= .34 * max(len(a), len(b))


def lean(S):
    """tilt in degrees at which the pieces fall into the clearest rows"""
    if len(S) < 6: return 0.
    x = np.array([(g.x0 + g.x1) / 2 for g in S]); y = np.array([g.box[0][1] for g in S]); h = med([g.h for g in S]); a0 = med([g.box[2] for g in S if g.box[1][0] > 2.2 * g.box[1][1]], 0); best = (-1, 0)
    for a in np.arange(-15, 15.1, .5):
        t = np.radians(a); v = np.sort(y * np.cos(t) - x * np.sin(t)); d = np.abs(v[:, None] - v[None]); best = max(best, (float(np.exp(-(d / (.22 * h)) ** 2).sum() / len(v)) * np.exp(-((a - a0) / 6) ** 2), a))
    return best[1]


FLAT = not os.environ.get('NOFLAT')


def flatten(S):
    """rows of a photo often lean or bend a little across the page: find the lean and the bend that make the rows sharpest and take them out of the heights"""
    if len(S) < 12: return
    x = np.array([(g.x0 + g.x1) / 2 for g in S]); y = np.array([g.box[0][1] for g in S], float); W = np.array([g.x1 - g.x0 for g in S]); h = med([g.h for g in S]); half = max(1., (x.max() - x.min()) / 2); u = (x - (x.max() + x.min()) / 2) / half
    a = [np.tan(np.radians(g.box[2])) for g in S if g.box[1][0] > 4 * g.box[1][1]]; a0 = med(a, 0) * half / h; far = np.abs(u[:, None] - u[None]) > .25          # everything in line heights per half page
    def score(p, c): v = (y - (p * u + c * u * u) * h) / h; d = v[:, None] - v[None]; return float((np.exp(-(d / .16) ** 2) * far).sum())
    base = score(0, 0); best = (base * 1.06 + 1, 0., 0.)
    for step, P, C in ((.12, np.arange(-2.4, 2.41, .12), np.arange(-.9, .91, .15)), (.03, None, None)):
        if P is None: P = best[1] + np.arange(-.12, .121, .03); C = best[2] + np.arange(-.12, .121, .04)
        for p in P:
            for c in C: q = score(p, c) * np.exp(-((p - a0) / 1.1) ** 2 - (c / .9) ** 2); best = max(best, (q, float(p), float(c)))
    if best[1] or best[2]:
        key = lambda: sorted(sorted(map(id, r)) for r in group_rows(S)); n = key(); V = (best[1] * u + best[2] * u * u) * h
        for g, v in zip(S, V): g.cy -= v; g.y0 -= v; g.y1 -= v
        if key() == n:                                                       # the same rows as before: leave the page as it was, or two short notes could swap places
            for g, v in zip(S, V): g.cy += v; g.y0 += v; g.y1 += v


def group_rows(S):
    R = []
    for g in sorted(S, key=lambda g: g.cy):
        for r in reversed(R[-4:]):
            if abs(med([q.cy for q in r]) - g.cy) < .5 * min(g.h, med([q.h for q in r])) and all(min(q.x1, g.x1) - max(q.x0, g.x0) < .5 * min(q.x1 - q.x0, g.x1 - g.x0) for q in r): r.append(g); break
        else: R.append([g])
    return [sorted(r, key=lambda g: g.x0) for r in sorted(R, key=lambda r: med([g.cy for g in r]))]


def bill_rows(S):
    """rows and the handwritten bill in them; when its sums do not work out, small leans of the page are tried and the one that proves more of the bill is kept"""
    good = lambda h: (h['total'] is not None, len(h['rows']) - 2 - h['loose'] - h['repaired']) if h else (False, 0)
    RR = group_rows(S); h = handbill(RR); best = good(h); n = len(h['rows']) if h else 0
    if best[0] or len(S) < 4: return RR, h
    x = [(g.x0 + g.x1) / 2 for g in S]; a, b = min(x), max(x); H = med([g.h for g in S]); y = [g.cy for g in S]; keep = y
    for l in (-.3, .3, -.6, .6, -.9, .9, -1.3, 1.3):
        for g, v, u in zip(S, y, x): g.cy = v - l * H * (u - (a + b) / 2) / max(1., (b - a) / 2)
        R2 = group_rows(S); h2 = handbill(R2); q = good(h2)
        if q[1] >= best[1] and q > best and (q[0] or len(h2['rows']) >= n): best = q; RR, h, keep = R2, h2, [g.cy for g in S]
        if best[0]: break
    for g, v, w in zip(S, y, keep): g.cy = w; g.y0 += w - v; g.y1 += w - v
    return RR, h


def columns(R, tol=.1):
    """x ranges of the table columns shared by these rows"""
    a, b = min(g.x0 for r in R for g in r), max(g.x1 for r in R for g in r); n = 600; cov = np.zeros(n)
    for r in R:
        z = np.zeros(n)
        for g in r: z[int((g.x0 - a) / (b - a + 1) * n):int((g.x1 - a) / (b - a + 1) * n) + 1] = 1
        cov += z
    on = cov > tol * len(R); C = []; i = 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]: j += 1
            C.append((a + i / n * (b - a), a + j / n * (b - a))); i = j
        else: i += 1
    return C


def regular(T, C):
    """is this really a table, and not a drawing, a formula or a sentence with wide gaps? Column headings or amounts prove it; otherwise the cells must stand in line and be filled"""
    full = [r for r in T if len(r) >= 3]; P = [g for r in full for g in r]; H = med([g.h for g in P]); txt = ' '.join(g.text for g in P)
    if len(HEADS.findall(' '.join(g.text for r in T[:3] for g in r))) >= 2 or len(re.findall(r'\d\.\d\d(?!\d)', txt)) >= 4: return True
    if len(full) < 3 or sum(not re.search(r'[^\W_]', g.text) for g in P) >= .25 * len(P): return False
    col = {}
    for i, r in enumerate(full):
        for g in r: k = max(range(len(C)), key=lambda c: min(g.x1, C[c][1]) - max(g.x0, C[c][0])); q = col.setdefault(k, {}); a, b = q.get(i, (g.x0, g.x1)); q[i] = (min(a, g.x0), max(b, g.x1))
    n = sum(len(q) for q in col.values()); ok = 0
    for q in col.values():
        if len(q) < 2: continue
        ok += max(sum(abs(v - med(V)) <= .8 * H for v in V) for V in ([a for a, b in q.values()], [b for a, b in q.values()], [(a + b) / 2 for a, b in q.values()]))
    return n >= .5 * len(full) * len(C) and ok >= .8 * n


def find_tables(R):
    """runs of rows with 3+ aligned pieces. -> [(first row, last row, columns)]"""
    out = []; i = 0
    while i < len(R):
        if len(R[i]) < 3: i += 1; continue
        j = i + 1; last = i
        while j < len(R) and j - last <= 4:
            gap = med([g.cy for g in R[j]]) - med([g.cy for g in R[last]]); h = med([g.h for g in R[last]])
            if gap > 5.5 * h * (j - last): break
            if len(R[j]) >= 3: last = j
            j += 1
        T = R[i:last + 1]; full = [r for r in T if len(r) >= 3]
        if len(full) >= 2:
            C = columns(full); L = [len(g.text) for r in full for g in r]
            if len(C) >= 3 and sum(L) / len(L) < 28 and med([len(r) for r in full]) >= .6 * len(C) and regular(T, C): out.append((i, last, C)); i = last + 1; continue
        i += 1
    return out


def cells(R, C):
    T = []
    for r in R:
        row = [''] * len(C); cf = [1.] * len(C)
        for g in r:
            k = max(range(len(C)), key=lambda c: min(g.x1, C[c][1]) - max(g.x0, C[c][0])); row[k] = (row[k] + ' ' + g.text).strip(); cf[k] = min(cf[k], g.conf)
        if T and sum(bool(x) for x in row) == 1 and len(C) > 2 and row[0] == '' and T[-1][0][row.index(max(row, key=len))]:   # wrapped cell text belongs to the row above
            k = row.index(max(row, key=len)); T[-1][0][k] += ' ' + row[k]; continue
        T.append((row, cf))
    return [t[0] for t in T], [t[1] for t in T]


def join_heads(T, F, C):
    """a heading that sits beside its numbers, not above them, still belongs to them"""
    C = list(C); c = 0
    while c < len(T[0]):
        if T[0][c] and len(T) > 2 and not any(r[c] for r in T[1:]):
            near = sorted((k for k in (c - 1, c + 1) if 0 <= k < len(C) and not T[0][k] and any(r[k] for r in T[1:])), key=lambda k: max(C[k][0] - C[c][1], C[c][0] - C[k][1]))
            if near:
                T[0][near[0]] = T[0][c]; F[0][near[0]] = F[0][c]
                for r in T + F: del r[c]
                del C[c]; continue
        c += 1


def split_columns(S, depth=0):
    """newspaper style columns: -> groups of pieces in reading order"""
    R = group_rows(S)
    if depth > 3 or len(R) < 6: return [S]
    a, b = min(g.x0 for g in S), max(g.x1 for g in S); h = med([g.h for g in S], 10); best = None
    for x in np.linspace(a + .2 * (b - a), b - .2 * (b - a), 41):
        run = []; cur = []
        for r in R + [None]:
            if r is not None and not any(g.x0 < x - .3 * h and g.x1 > x + .3 * h for g in r): cur.append(r)
            else: run = max(run, cur, key=len); cur = []
        l = [g for r in run for g in r if (g.x0 + g.x1) / 2 < x]; q = [g for r in run for g in r if (g.x0 + g.x1) / 2 >= x]
        if len(l) >= 4 and len(q) >= 4 and med([len(g.text) for g in l]) >= 12 and med([len(g.text) for g in q]) >= 12 and (best is None or len(run) > best[0]): best = (len(run), run, l, q)
    if not best or best[0] < 5: return [S]
    _, run, l, q = best; i = R.index(run[0]); j = R.index(run[-1]); top = [g for r in R[:i] for g in r]; bot = [g for r in R[j + 1:] for g in r]
    return [x for x in ([top] if top else []) + split_columns(l, depth + 1) + split_columns(q, depth + 1) + (split_columns(bot, depth + 1) if bot else []) if x]


def titled(i, b, R, x0, x1, H):
    """first line, short and centred over full lines: a title"""
    l, r = b['x'] - x0, x1 - b['x1']
    return i == 0 and len(R) > 2 and len(b['text']) < 60 and min(l, r) > .04 * (x1 - x0) and min(l, r) > .5 * max(l, r) and len(R[1]) == 1 and R[1][0].x1 > b['x1'] + .5 * H


KNOWN = set()          # words of the dictionary, filled when the scanner starts


def glue(a, b):
    """a word broken over two lines"""
    if re.search(r'[a-z]-$', a): return a[:-1] + b
    m, q = re.search(r'([\u0900-\u097f]+)-$', a), re.match(r'[\u0900-\u097f]+', b)
    return a[:-1] + b if m and q and m.group(1) + q.group() in KNOWN else a + ' ' + b


BUL = re.compile(r'^\s*([-•*–·●▪]|\(?[0-9०-९]{1,2}[.)]|\(?[a-zA-Zक-ह][.)])\s+(?=\S)')


def boxes_to_tick(gray, h):
    """small hand or printed squares: -> [(x, y, size, ticked)]"""
    b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12); C, H = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c, q in zip(C, H[0] if H is not None else []):
        if q[3] != -1: continue
        x, y, w, z = cv2.boundingRect(c)
        if not (.5 * h < w < 1.7 * h and .8 < w / z < 1.25): continue
        p = b[y:y + z, x:x + w] > 0; e = max(2, w // 7); side = [p[:e].any(0).mean(), p[-e:].any(0).mean(), p[:, :e].any(1).mean(), p[:, -e:].any(1).mean()]
        if min(side) < .93: continue
        i = p[2 * e:-2 * e, 2 * e:-2 * e]
        if i.size: out.append((x, y, w, bool(i.mean() > .1), float(i.mean())))
    return out


def blocks(S, ticks=()):
    """pieces -> ordered list of heading / paragraph / list / table / pair / checkbox"""
    out = []; H = med([g.h for g in S], 20)
    for grp in split_columns(S):
        R = group_rows(grp); T = {t[0]: t for t in find_tables(R)}; i = 0; x0, x1 = min(g.x0 for g in grp), max(g.x1 for g in grp)
        while i < len(R):
            if i in T:
                _, j, C = T[i]; c, cf = cells(R[i:j + 1], C); join_heads(c, cf, C); c = fix_numbers(c); out.append(dict(type='table', rows=c, conf=cf, y=R[i][0].y0)); i = j + 1; continue
            r = R[i]; t = '  '.join(g.text for g in r); h = max(g.h for g in r); b = dict(text=t, y=min(g.y0 for g in r), y1=max(g.y1 for g in r), h=h, x=r[0].x0, x1=r[-1].x1, conf=min(g.conf for g in r)); i += 1
            k = [q for q in ticks if b['y'] - .3 * h < q[1] + q[2] / 2 < b['y1'] + .3 * h and -1.2 * h < r[0].x0 - (q[0] + q[2]) < 2.5 * h or (abs(q[0] - r[0].x0) < .5 * h and b['y'] - .2 * h < q[1] + q[2] / 2 < b['y1'] + .2 * h)]
            if k: b.update(type='checkbox', ticked=k[0][3], text=re.sub(r'^\s*[\[\(]?[□☐☑Xx0OD\]\)|/VvLl]{1,2}[\]\)]?\s+(?=\S{2})', '', t))
            elif len(r) >= 2 and r[1].x0 - r[0].x1 > 1.5 * H: b.update(type='pair', parts=[g.text for g in r])
            elif BUL.match(t): b.update(type='list')
            elif h > 1.35 * H and len(t) < 70 and b['x1'] - b['x'] < .8 * (x1 - x0) or titled(i - 1, b, R, x0, x1, H): b.update(type='heading', level=1 if h > 1.8 * H else 2)
            else:
                p = out[-1] if out else None
                if p and p['type'] in ('paragraph', 'list') and b['y'] - p['y1'] < 1.1 * H and b['y1'] > p['y1'] and abs(h - p['h']) < .7 * H and p['x1'] > x1 - .18 * (x1 - x0) and (p['type'] == 'paragraph' or b['x'] > p['x'] + .3 * H):
                    p['text'] = glue(p['text'], t); p.update(y1=b['y1'], x1=b['x1'], conf=min(p['conf'], b['conf'])); continue
                b.update(type='paragraph')
            out.append(b)
    return out


# ---------------------------------------------------------------- bills
def num(t):
    t = re.sub(r'(?<=[\d,.])[oO](?=[\d,.]|$)', '0', re.sub(r'[₹$€£\s]|Rs\.?|रु\.?', '', t.translate(str.maketrans('०१२३४५६७८९', '0123456789')))).strip('/-=:।')
    t = re.sub(r'^(\d[\d,]*)[,](\d{2})$', r'\1.\2', t)          # 1,740,00 can only be 1,740.00
    if not re.fullmatch(r'\d[\d,]*(\.\d{1,2})?', t): return None
    return float(t.replace(',', ''))


UNIT = re.compile(r'(?<![A-Za-z0-9])([SOoIl0-9]{1,4})(?=\s?(?:kg|g|gm|ml|mm|cm|L|W|किलो|ग्राम|लीटर|मीटर|इंच)(?![A-Za-z]))'); LET = str.maketrans('SsOoIl|।ABZ', '55001111482')


def tidy(t):
    """Skg -> 5kg, S00g -> 500g"""
    t = re.sub(r'\s*[।|]\s*(?=(?:किलो|ग्राम|लीटर|मीटर|इंच|दर्जन|kg|gm|ml|cm|mm)(?![A-Za-z]))', ' 1 ', t).strip()      # a lone stroke before a unit is a one
    t = re.sub(r'(\d)\s?/\s?[.,](?=\s|$)', r'\1/-', t)                                                       # 500/. is a badly read 500/-
    return UNIT.sub(lambda m: m.group(1).translate(LET), t)


def fix_numbers(T):
    """in columns that hold numbers, letters that look like digits become digits and lost decimal points come back"""
    for c in range(len(T[0]) if T else 0):
        V = [r[c].strip() for r in T[1:] if r[c].strip()]
        if len(V) < 2 or sum(bool(re.fullmatch(r'[₹\d.,\s]+', v)) for v in V) < .55 * len(V): continue
        money = sum(bool(re.fullmatch(r'[₹\s]*[\d,]*\.\d\d', v)) for v in V) >= .5 * len(V)
        for r in T[1:]:
            v = r[c].strip()
            if re.fullmatch(r'[₹\d.,\sSsOoIl|।ABZ]+', v) and (len(v) < 3 or sum(x.isdigit() for x in v) >= .5 * len(v)):
                v = v.translate(LET)
                if money and not re.fullmatch(r'(₹\s?)?\d{1,3}(,\d{2,3})*\.\d\d', v):     # leave amounts that are already well formed alone
                    d = re.sub(r'[^\d]', '', v)
                    if not re.search(r'[.,]\d\d$', v) and re.search(r',\d{4,5}$', v) or re.search(r'[.,]\d\d$', v):
                        a, b = d[:-2], d[-2:]; h, u = a[:-3], a[-3:]; g = []
                        while len(h) > 2: g.insert(0, h[-2:]); h = h[:-2]
                        v = ('₹ ' if '₹' in v else '') + ','.join(([h] if h else []) + g + [u]) + '.' + b if a else v
                r[c] = v
    if T and len(T) > 3:                                    # row numbers: between 3 and 5 there can only be a 4
        v = [int(r[0]) if re.fullmatch(r'[0-9]{1,3}', r[0].strip()) else None for r in T[1:]]
        for k in range(1, len(v) - 1):
            if v[k - 1] is not None and v[k + 1] == v[k - 1] + 2 and v[k] != v[k - 1] + 1 and len(T[k + 1][0].strip()) <= 2: v[k] = v[k - 1] + 1; T[k + 1][0] = str(v[k])
    return T


def gstin_find(lines):
    """GST number with look-alikes put right: its pattern fixes which places are digits and which are letters"""
    D = dict(zip('OQDILSBZGA', '0001158264')); L = dict(zip('0158264', 'OISBZGA'))
    for t in lines:
        u = t.upper(); tag = 'GST' in u; u = re.sub(r'[^A-Z0-9]', '', u.split('GSTIN')[-1] if 'GSTIN' in u else u)
        for i in range(len(u) - 14):
            g = ''.join(D.get(c, c) if k in (0, 1, 7, 8, 9, 10) else L.get(c, c) if k in (2, 3, 4, 5, 6, 11) else 'Z' if k == 13 and c in '27' else c for k, c in enumerate(u[i:i + 15]))
            if re.fullmatch(r'\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]', g) and sum(x != y for x, y in zip(g, u[i:i + 15])) <= (3 if tag else 0): return g


def gstin_ok(g):
    A = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'; s = 0
    for i, c in enumerate(g[:14]): p = A.index(c) * (1 + i % 2); s += p // 36 + p % 36
    return A[(36 - s % 36) % 36] == g[14]


HEAD = dict(item=r'item|description|particular|product|goods|विवरण|वस्तु|सामान|नाम', qty=r'qty|quantity|मात्रा|नग', rate=r'rate|price|दर|मूल्य|भाव', amount=r'amount|total|राशि|रकम|कुल|योग', hsn=r'hsn|sac')
TOT = [('subtotal', r'sub\s*-?total|taxable|उप\s*योग'), ('cgst', r'c\s*gst'), ('sgst', r's\s*gst'), ('igst', r'i\s*gst'), ('discount', r'discount|छूट'), ('total', r'grand\s*total|net\s*(amount|payable)|amount\s*(due|payable)|total|कुल\s*(राशि|योग)?|देय')]


def fields(B, lines):
    """what a bill says, with its sums checked"""
    F = {}; txt = '\n'.join(lines); g = gstin_find(lines)
    if g: F['gstin'] = g; F['gstin_checksum_ok'] = gstin_ok(g)
    for k, p in (('date', r'(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})'), ('invoice_no', r'(?:invoice|bill|बिल)\s*(?:no|number|नं|संख्या|सं)?\s*\.?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]*\d[A-Z0-9/-]*)'), ('phone', r'(?<!\d)((?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5})(?!\d)'), ('name', r'(?:^|\n|  )\s*(?:name|customer|नाम|ग्राहक)\s*[:-]\s*(.+?)(?=  |\n|$)')):
        m = re.search(p, txt, re.I)
        if m: F[k] = m.group(1).strip()
    for b in B:
        if b['type'] == 'table' and 'items' not in F:
            for hi, r in enumerate(b['rows'][:3]):
                col = {}
                for i, c in enumerate(r):
                    for k, p in HEAD.items():
                        if k not in col and i not in col.values() and re.search(p, c, re.I): col[k] = i; break
                if 'amount' in col and len(col) >= 3: break
            else: continue
            it = []
            for r in b['rows'][hi + 1:]:
                d = {k: (num(r[i]) if k in ('qty', 'rate', 'amount') else r[i]) for k, i in col.items()}
                if d.get('amount') is None and d.get('qty') is None: continue
                if None not in (d.get('qty'), d.get('rate'), d.get('amount')): d['sum_ok'] = abs(d['qty'] * d['rate'] - d['amount']) < .02 * max(1, d['amount']) ** .5 + .05
                it.append(d)
            if it: F['items'] = it; F['_y'] = b['y']
    for b in B:
        P = b.get('parts') or [x for r in b.get('rows', []) for x in ['  '.join(r)]] or [b.get('text', '')]; P = P if b['type'] == 'pair' else [y for x in P for y in x.split('  ')]
        for a, v in zip(P, P[1:]):
            if num(v) is None: continue
            for k, p in TOT:
                if re.search(p, a, re.I):
                    if k not in F or k == 'total': F[k] = num(v)
                    break
    h = [b for b in B if b.get('text') and b['type'] in ('heading', 'paragraph')]
    if h and ('items' in F or 'gstin' in F): F['shop'] = max(h[:3], key=lambda b: b['h'])['text']
    it = [i['amount'] for i in F.get('items', []) if i.get('amount')]
    if it and 'subtotal' in F: F['items_add_up'] = abs(sum(it) - F['subtotal']) < .05 * len(it) + .01
    if 'total' in F and 'subtotal' in F: F['total_adds_up'] = abs(F['subtotal'] + F.get('cgst', 0) + F.get('sgst', 0) + F.get('igst', 0) - F.get('discount', 0) - F['total']) <= 1.
    F.pop('_y', None); return F


# ---------------------------------------------------------------- the whole thing
class MiniPini:
    def __init__(s, reader, det='models/PP-OCRv6_tiny_det/inference.onnx', words='exp/words.bin', side=1280, threads=2, partner=None, third=None):
        s.read = reader if callable(reader) else Reader(reader, words if words and os.path.exists(words) else None, threads, partner, third); s.det = Detector(det, side=side)
        if getattr(s.read, 'lex', None): KNOWN.update(s.read.lex.d)

    def upright(s, im):
        """fix perspective, quarter turns, upside-down pages and tilt"""
        info = {}; B = s.det(im); q = find_page(im)
        if q is not None and B:                         # a shadow can look like a paper edge: never cut text off
            e = [q[(i + 1) % 4] - q[i] for i in range(4)]; sq_ = all(abs(float(np.dot(a, b))) < .3 * np.linalg.norm(a) * np.linalg.norm(b) for a, b in zip(e, e[1:] + e[:1]))
            if sq_ and all(cv2.pointPolygonTest(q.reshape(-1, 1, 2), (float(p[0]), float(p[1])), True) > -4 for b in B for p in b[3]): im = straighten(im, q); info['page_cut_out'] = True; B = s.det(im)
        if len(B) < 2: return im, B, info
        turned = lambda b: abs(b[3][:, 1].max() - b[3][:, 1].min()) > 1.6 * abs(b[3][:, 0].max() - b[3][:, 0].min())
        L = [b for b in B if max(b[1]) > 2.5 * min(b[1])] or B
        if sum(map(turned, L)) > .6 * len(L): im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE); info['turned'] = 90; B = s.det(im); L = [b for b in B if max(b[1]) > 2.5 * min(b[1])] or B
        L = sorted(L, key=lambda b: -b[1][0])[:7]; up = dn = 0; read = (lambda c: s.read(c, True)) if getattr(s.read, 'p', None) else s.read
        for i, b in enumerate(L):
            c = crop(im, b); up += read(c)[1]; dn += read(cv2.rotate(c, cv2.ROTATE_180))[1]
            if i and up > dn * 1.25: break                                 # clearly the right way up
        if dn > up * 1.08: im = cv2.rotate(im, cv2.ROTATE_180); info['turned'] = (info.get('turned', 0) + 180) % 360; B = s.det(im)
        t = med([b[2] for b in B if b[1][0] > 3 * b[1][1]])
        if abs(t) > .6: im = rotate(im, t); info['tilt_fixed'] = round(t, 1); B = s.det(im)
        return im, B, info

    def scan(s, im):
        if isinstance(im, str): im = cv2.imread(im)
        if im is None: raise ValueError('cannot read this picture')
        if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        k = 3200 / max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        im, B, info = s.upright(im); S = []; _, C, Q, _ = cv2.QRCodeDetector().detectAndDecodeMulti(im); codes = [t for t in (C or ()) if t]
        Q = [q.reshape(-1, 1, 2).astype(np.float32) for q in (Q if Q is not None else ())]; inq = lambda x, y: any(cv2.pointPolygonTest(q, (float(x), float(y)), True) > -6 for q in Q); B = [b for b in B if not inq(*b[0])]
        for again in (0, 1):
            S = []; odds = {}
            if getattr(s.read, 'p', None):                                 # find a pattern in the background, and the true tilt, before the slow reading
                for i, b in enumerate(B):
                    t, c, w = s.read(crop(im, b), True); odds[i] = s.read.q
                    if t.strip() and c > .3: S.append(Seg(b, tidy(t), c, w)); S[-1].i = i
                D = decor(S)
                if D:
                    info['pattern_ignored'] = len(D); a = 0 if again else lean([g for j, g in enumerate(S) if j not in D])
                    if abs(a) >= 1: im = rotate(im, a); info['tilt_fixed'] = round(info.get('tilt_fixed', 0) + a, 1); B = s.det(im); continue
                gone = {S[j].i for j in D}; S = []
            else: gone = ()
            for i, b in enumerate(B):
                if i in gone: continue
                t, c, w = s.read(crop(im, b), False, odds[i]) if odds else s.read(crop(im, b))
                if t.strip() and c > .3: S.append(Seg(b, tidy(t), c, w)); S[-1].un = [w[i][0] for i in sorted(getattr(s.read, 'doubt', ())) if i < len(w)]
            D = decor(S); S = [g for j, g in enumerate(S) if j not in D]
            if not D: break
            info['pattern_ignored'] = info.get('pattern_ignored', 0) + len(D)
            if again or odds: break
            a = lean(S)                 # the pattern may have fooled the straightening
            if abs(a) < 1: break
            im = rotate(im, a); info['tilt_fixed'] = round(info.get('tilt_fixed', 0) + a, 1); B = s.det(im)
        G = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); K = boxes_to_tick(G, med([g.h for g in S], 20) * .7) if S else []; K = [k for k in K if not inq(k[0] + k[2] / 2, k[1] + k[2] / 2)]
        FLAT and flatten(S)
        bl = blocks(S, K) if S else []; [prove(b['rows']) for b in bl if b['type'] == 'table']; RR, h = bill_rows(S) if S and not any(b['type'] == 'table' and sum(len(HEADS.findall(' '.join(x))) for x in b['rows'][:3]) >= 2 and filled(b['rows']) for b in bl) else (group_rows(S), None)
        if h:                                                                # a handwritten bill whose sums work out
            q = [g for r in RR[h['first']:h['last'] + 1] for g in r]; y0, y1 = min(g.y0 for g in q), max(g.y1 for g in q); in_ = lambda b: b['y'] > y0 - 5 and b.get('y1', b['y']) < y1 + 5
            t = dict(type='table', rows=h['rows'], conf=[[1.] * len(r) for r in h['rows']], y=y0, sums_ok=h['total'] is not None, repaired=h['repaired']); up = [b for b in bl if not in_(b) and b['y'] < y0]; bl = up + [t] + [b for b in bl if not in_(b) and b['y'] >= y0]
        lines = ['  '.join(g.text for g in r) for r in group_rows(S)]
        F = fields(bl, lines)
        if h: F['items'] = [x for x in F.get('items', []) if x.get('item') or x.get('rate')]; F.pop('total', None); h['total'] and F.update(total=h['sum'], pieces=float(h['rows'][-1][1]))
        unsure = [w for g in S for w in getattr(g, 'un', [])]
        return dict(image=im, photo=info, segs=S, blocks=bl, lines=lines, codes=codes, unsure=unsure, fields=F)


# ---------------------------------------------------------------- outputs
def to_text(r): return '\n'.join(r['lines'])


def to_markdown(r):
    o = []
    for b in r['blocks']:
        t = b['type']; esc = lambda c: c.replace('|', '\\|')
        if t == 'table': R = b['rows']; o.append('\n'.join(['| ' + ' | '.join(map(esc, R[0])) + ' |', '|' + '---|' * len(R[0])] + ['| ' + ' | '.join(map(esc, x)) + ' |' for x in R[1:]]))
        elif t == 'heading': o.append('#' * b['level'] + ' ' + b['text'])
        elif t == 'checkbox': o.append(f"- [{'x' if b['ticked'] else ' '}] {b['text']}")
        elif t == 'list': o.append(re.sub(r'^\s*[-•*–·●▪]\s*', '- ', b['text']))
        elif t == 'pair': o.append('  '.join(b['parts']))
        else: o.append(b['text'])
    s = ''
    for i, x in enumerate(o): tight = i and all(r['blocks'][j]['type'] in ('list', 'checkbox') for j in (i, i - 1)); s += ('' if not i else '\n' if tight else '\n\n') + x
    return s + ''.join(f'\n\nQR code: {c}' for c in r['codes']) + '\n'


def to_json(r):
    return json.dumps(dict(photo=r['photo'], text=to_text(r), blocks=[{k: v for k, v in b.items() if k in ('type', 'text', 'rows', 'parts', 'level', 'ticked')} for b in r['blocks']], bill=r['fields'], codes=r['codes'], unsure=r['unsure'],
                           pieces=[dict(text=g.text, box=[round(v) for v in (g.x0, g.y0, g.x1, g.y1)], confidence=round(g.conf, 3)) for g in r['segs']]), ensure_ascii=False, indent=1)


def tables(r): return [b['rows'] for b in r['blocks'] if b['type'] == 'table']


def to_csv(r):
    q = lambda c: '"' + c.replace('"', '""') + '"' if re.search(r'[",\n]', c) else c
    return '\ufeff' + '\n\n'.join('\n'.join(','.join(map(q, x)) for x in t) for t in tables(r)) + '\n'


def to_xlsx(r):
    """tables (or lines when there are none) as an Excel file; amounts become real numbers"""
    esc = lambda c: re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', c).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'); T = tables(r) or [[[l] for l in r['lines']]]; b = io.BytesIO(); z = zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED); n = len(T); X = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'; ns = 'http://schemas.openxmlformats.org'
    def cell(i, j, c):
        a = (chr(64 + j // 26) if j >= 26 else '') + chr(65 + j % 26) + str(i + 1); v = num(c)
        return f'<c r="{a}"><v>{v}</v></c>' if v is not None and not re.match(r'0\d', c) and len(c) < 15 else f'<c r="{a}" t="inlineStr"><is><t xml:space="preserve">{esc(c)}</t></is></c>'
    z.writestr('[Content_Types].xml', X + f'<Types xmlns="{ns}/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' + ''.join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(n)) + '</Types>')
    z.writestr('_rels/.rels', X + f'<Relationships xmlns="{ns}/package/2006/relationships"><Relationship Id="r1" Type="{ns}/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    z.writestr('xl/workbook.xml', X + f'<workbook xmlns="{ns}/spreadsheetml/2006/main" xmlns:r="{ns}/officeDocument/2006/relationships"><sheets>' + ''.join(f'<sheet name="Table {i + 1}" sheetId="{i + 1}" r:id="r{i + 1}"/>' for i in range(n)) + '</sheets></workbook>')
    z.writestr('xl/_rels/workbook.xml.rels', X + f'<Relationships xmlns="{ns}/package/2006/relationships">' + ''.join(f'<Relationship Id="r{i + 1}" Type="{ns}/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(n)) + '</Relationships>')
    for i, t in enumerate(T): z.writestr(f'xl/worksheets/sheet{i + 1}.xml', X + f'<worksheet xmlns="{ns}/spreadsheetml/2006/main"><sheetData>' + ''.join(f'<row r="{y + 1}">' + ''.join(cell(y, x, c) for x, c in enumerate(row)) + '</row>' for y, row in enumerate(t)) + '</sheetData></worksheet>')
    z.close(); return b.getvalue()


def to_pdf(r):
    """the straightened photo with invisible, searchable and copyable text on top (Hindi too)"""
    im = r['image']; H, W = im.shape[:2]; k = 595 / W; h = H * k; ch = sorted({c for g in r['segs'] for w in g.words for c in w[0] + ' '}); ID = {c: i + 1 for i, c in enumerate(ch)}; o = [f'q 595 0 0 {h:.1f} 0 0 cm /I Do Q BT 3 Tr']
    for g in r['segs']:
        for w, a, b, _ in g.words:
            x0, x1 = g.x0 + a * (g.x1 - g.x0), g.x0 + b * (g.x1 - g.x0); s = max(1, (g.y1 - g.y0) * k * .75); o.append(f'/F {s:.1f} Tf {max(1, 100 * (x1 - x0) * k / (len(w) * s * .5)):.0f} Tz 1 0 0 1 {x0 * k:.1f} {h - (g.y1 - .2 * (g.y1 - g.y0)) * k:.1f} Tm <' + ''.join(f'{ID[c]:04x}' for c in w + ' ') + '> Tj')
    J = cv2.imencode('.jpg', im, [1, 80])[1].tobytes(); C = zlib.compress(('\n'.join(o) + ' ET').encode()); it = [f'<{i:04x}> <{c.encode("utf-16-be").hex()}>' for c, i in ID.items()]
    U = ('/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def /CMapType 2 def 1 begincodespacerange <0000> <ffff> endcodespacerange\n' + '\n'.join(f'{len(it[i:i + 100])} beginbfchar\n' + '\n'.join(it[i:i + 100]) + '\nendbfchar' for i in range(0, len(it), 100)) + '\nendcmap end end').encode()
    O = [b'<</Type/Catalog/Pages 2 0 R>>', b'<</Type/Pages/Kids[3 0 R]/Count 1>>', f'<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 {h:.1f}]/Contents 4 0 R/Resources<</XObject<</I 5 0 R>>/Font<</F 6 0 R>>>>>>'.encode(), b'<</Length %d/Filter/FlateDecode>>stream\n' % len(C) + C + b'\nendstream', f'<</Type/XObject/Subtype/Image/Width {W}/Height {H}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length {len(J)}>>stream\n'.encode() + J + b'\nendstream',
         b'<</Type/Font/Subtype/Type0/BaseFont/Hidden/Encoding/Identity-H/DescendantFonts[7 0 R]/ToUnicode 8 0 R>>', b'<</Type/Font/Subtype/CIDFontType2/BaseFont/Hidden/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>/DW 500/FontDescriptor 9 0 R>>', b'<</Length %d>>stream\n' % len(U) + U + b'\nendstream', b'<</Type/FontDescriptor/FontName/Hidden/Flags 4/FontBBox[0 -200 1000 900]/ItalicAngle 0/Ascent 800/Descent -200/CapHeight 700/StemV 80>>']
    p = b'%PDF-1.5\n'; X = []
    for i, x in enumerate(O): X.append(len(p)); p += b'%d 0 obj' % (i + 1) + x + b'\nendobj\n'
    return p + b'xref\n0 %d\n0000000000 65535 f \n' % (len(O) + 1) + b''.join(b'%010d 00000 n \n' % x for x in X) + b'trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF' % (len(O) + 1, len(p))


OUT = dict(txt=to_text, md=to_markdown, json=to_json, csv=to_csv, xlsx=to_xlsx, pdf=to_pdf)
def near(*names):
    """first of these files that exists next to this script or in the working folder"""
    here = os.path.dirname(os.path.abspath(__file__))
    return next((p for n in names for p in (os.path.join(here, n), n) if os.path.exists(p)), names[0])


if __name__ == '__main__':
    import argparse; p = argparse.ArgumentParser(description='Mini Pini OCR: reads Hindi and English from a photo'); p.add_argument('photo', nargs='+'); p.add_argument('--out', default='md', choices=OUT); p.add_argument('--model', default=near('reader.onnx', 'exp/m34_int8.onnx')); p.add_argument('--det', default=near('lines.onnx', 'models/PP-OCRv6_tiny_det/inference.onnx')); p.add_argument('--words', default=near('words.bin', 'exp/words.bin')); p.add_argument('--save', help='file to write (one photo only)')
    a = p.parse_args(); M = MiniPini(a.model, a.det, a.words)
    for photo in a.photo:
        x = OUT[a.out](M.scan(photo)); f = a.save if a.save and len(a.photo) == 1 else (os.path.splitext(photo)[0] + '.' + a.out if isinstance(x, bytes) or len(a.photo) > 1 else None)
        if f: open(f, 'wb').write(x if isinstance(x, bytes) else x.encode()); print('saved', f)
        else: print(x)
