"""handwritten shop bills without printed columns: find quantity, size, item, rate and amount with the bill's own sums.
A number is only corrected when the two others in its row prove it (quantity x rate = amount) and the reading was close to it."""
import re
DIG = str.maketrans({'o': '0', 'O': '0', 'D': '0', 'Q': '0', 'l': '1', 'I': '1', 'i': '1', '|': '1', 'a': '3', 'y': '4', 's': '5', 'S': '5', 'b': '6', 'g': '9', 'z': '2', 'Z': '2', 'B': '8', 'T': '7'})
UNIT = {'pc': 'Pc', 'pcs': 'Pcs', 'kg': 'Kg', 'mtr': 'Mtr', 'mt': 'Mtr', 'ltr': 'Ltr', 'doz': 'Doz', 'dz': 'Doz', 'box': 'Box', 'set': 'Set', 'nos': 'Nos', 'pkt': 'Pkt', 'bag': 'Bag', 'gm': 'Gm'}


def edits(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def value(t):
    """the number a piece of text stands for, or None"""
    t = re.sub(r'(?i)^(rs\.?|₹)\s*', '', t.strip()); t = re.sub(r'(/-|/=|-/|=)$|[.=]\s?00$', '', t).replace(',', '').replace(' ', '')
    return float(t) if re.fullmatch(r'\d{1,9}(\.\d{1,2})?', t) else None


def show(v): return str(int(v)) if v == int(v) else f'{v:.2f}'


def size(t):
    """28/34, also when the slash was read as a 1 or lost"""
    m = re.fullmatch(r'(\w{2})\s*[/\-–xX×|]\s*(\w{2})', t); c = [(m[1], m[2])] if m else [(t[:2], t[2:])] if re.fullmatch(r'\w{4}', t) else [(t[:2], t[3:])] if re.fullmatch(r'\w{2}[1lI7]\w{2}', t) else []
    for a, b in c:
        a, b = a.translate(DIG), b.translate(DIG)
        if a.isdigit() and b.isdigit() and 14 <= int(a) < int(b) <= 60 and int(b) - int(a) <= 14: return f'{a}/{b}'
    return None


def solve(tok, amount):
    """(cost, quantity, rate, amount, where quantity, where rate) that fit together best; at least two of the three are as read"""
    N = []                                                                   # number, as read, first and last token
    for i, t in enumerate(tok):
        c = re.sub(r'[^\d/.]', '', t.translate(DIG) if re.search(r'\d', t) else ''); v = value(t)
        if v is None and c and len(re.sub(r'\D', '', c)) >= 1 and len(re.sub(r'\W', '', t)) <= 5: v = value(re.sub(r'\D', '', c)); c and N.append((v, c, i, i, .5))
        elif v is not None: N.append((v, t.replace(',', ''), i, i, 0))
        if i + 1 < len(tok) and t.isdigit() and tok[i + 1].isdigit() and len(t) + len(tok[i + 1]) <= 4: N.append((float(t + tok[i + 1]), t + tok[i + 1], i, i + 1, .3))
    A = [(value(amount), 0)] if value(amount) else []
    if not A: return None
    A += [(A[0][0] * 10, .9)]; best = None
    def offer(cost, q, r, a, x, y):
        nonlocal best
        if q >= 1 and r >= 1 and (best is None or cost < best[0]): best = (cost, q, r, a, x, y)
    for n, (q, qs, i, i2, qc) in enumerate(N):
        for (r, rs, j, j2, rc) in N[n + 1:]:
            if j <= i2 or r is None or q is None: continue
            for a, ac in A:
                base = ac + .02 * i + .01 * (len(tok) - 1 - j2)              # the quantity stands early in the row, the rate late
                if abs(q * r - a) < .01: offer(base + qc + rc, q, r, a, (i, i2), (j, j2)); continue
                if r and a % r == 0 and a / r < 5000: e = edits(show(a / r), qs); e <= min(2, .5 * len(show(a / r)) + .4) and offer(base + e + rc, a / r, r, a, (i, i2), (j, j2))
                if q and qc == 0 and a % q == 0: e = edits(show(a / q), rs); e <= min(2, .5 * len(show(a / q)) + .4) and offer(base + e, q, a / q, a, (i, i2), (j, j2))
            if qc == rc == 0 and q >= 2 and r >= 5: e = edits(show(q * r), show(A[0][0])); e <= 2 and len(show(q * r)) >= 4 and offer(1 + e + .02 * i + .01 * (len(tok) - 1 - j2), q, r, q * r, (i, i2), (j, j2))
    return best if best and best[0] < 3.2 else None


def guess(tok, a):
    """a row whose sum does not work out is still shown, as it was read"""
    v = [value(t) for t in tok]; n = [i for i, x in enumerate(v) if x is not None]
    if not n: return 99, None, None, a, (-1, -1), (-1, -2)
    q = n[1] if len(n) > 1 and n[0] == 0 and v[0] <= 30 else n[0]; r = n[-1]
    return 99, v[q], v[r] if r > q else None, a, (q, q), (r, r) if r > q else (-1, -2)


def handbill(R):
    """rows of pieces -> dict(rows, y, checked, total) or None when the sums do not show a bill"""
    P = []; loose = []
    words = lambda q: re.sub(r'([^\W\d_]{2,})(\d{2,})(?=\s|$)', r'\1 \2', ' '.join(g.text for g in q)).split()
    for k, r in enumerate(R):
        if len(r) < 2: continue
        t = words(r); last = value(r[-1].text) is not None; am = r[-1].text if last else t[-1]; tok = words(r[:-1]) if last else t[:-1]
        s = solve(tok, am) if value(am) and len(tok) >= 2 else None
        if s: P.append((k, tok, s))
        elif (value(am) or 0) >= 100 and len(tok) >= 2: loose.append((k, tok, guess(tok, value(am))))
    cand = sum(len(r) >= 2 and value(r[-1].text) is not None and value(r[-1].text) >= 100 and len(' '.join(g.text for g in r).split()) >= 3 for r in R[P[0][0]:P[-1][0] + 1]) if P else 0
    if len(P) < 2 or len(P) < .6 * cand: return None
    P = sorted(P + [o for o in loose if P[0][0] < o[0] < P[-1][0]], key=lambda p: p[0]); rows = []
    for n, (k, tok, (c, q, rt, a, x, y)) in enumerate(P, 1):
        sz = un = ''; it = []
        for i, w in enumerate(tok):
            if x[0] <= i <= x[1] or y[0] <= i <= y[1] or i < x[0]: continue
            z = size(w) if not sz and not it else None; u = UNIT.get(re.sub(r'\W', '', w).lower())
            if z: sz = z
            elif u and not un and i == x[1] + 1: un = u
            elif i == x[1] + 1 and len(re.sub(r'\W', '', w)) <= 1: continue                  # a pen mark after the quantity
            else: it.append(w)
        rows.append([str(n), '' if q is None else show(q), un, sz, ' '.join(it), '' if rt is None else show(rt), show(a), c])
    S = sum(float(r[6]) for r in rows); Q = sum(float(r[1] or 0) for r in rows); total = None; end = P[-1][0]
    for k in range(end + 1, min(len(R), end + 5)):                                    # the total written below, read or nearly read
        for g in R[k]:
            v = value(g.text)
            if v and edits(show(v), show(S)) <= (1 if len(show(S)) < 6 else 2): total = S; end = max(end, k)
            elif v and abs(v - Q) < .01: end = max(end, k)
    use = [j for j in range(8) if j == 7 or any(r[j] for r in rows)]; H = ['No', 'Qty', 'Unit', 'Size', 'Item', 'Rate', 'Amount']
    T = [[H[j] for j in use if j < 7]] + [[r[j] for j in use if j < 7] for r in rows]; f = [''] * len(T[0]); f[T[0].index('Qty')] = show(Q); f[-1] = show(S); f[0] = 'Total'; T.append(f)
    return dict(rows=T, first=P[0][0], last=end, total=total, sum=S, repaired=sum(.85 <= r[7] < 99 for r in rows), loose=sum(r[7] == 99 for r in rows))
