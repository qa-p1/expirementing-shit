"""handwritten shop bills without printed columns: find quantity, size, item, rate and amount with the bill's own sums.
A number is only corrected when the two others in its row prove it (quantity x rate = amount) and the reading was close to it."""
import re
DIG = str.maketrans({'o': '0', 'O': '0', 'D': '0', 'Q': '0', 'l': '1', 'I': '1', 'i': '1', '|': '1', 'a': '3', 'y': '4', 's': '5', 'S': '5', 'b': '6', 'g': '9', 'z': '2', 'Z': '2', 'B': '8', 'T': '7'})
UNIT = {'p': 'P', 'pc': 'Pc', 'pcs': 'Pcs', 'kg': 'Kg', 'mtr': 'Mtr', 'mt': 'Mtr', 'ltr': 'Ltr', 'doz': 'Doz', 'dz': 'Doz', 'box': 'Box', 'set': 'Set', 'nos': 'Nos', 'pkt': 'Pkt', 'bag': 'Bag', 'gm': 'Gm'}


def edits(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


HIN = str.maketrans('०१२३४५६७८९', '0123456789')


def value(t):
    """the number a piece of text stands for, or None"""
    t = re.sub(r'(?i)^(rs\.?|₹)\s*', '', t.strip().translate(HIN)); t = re.sub(r'\s*(?<=\d)(/-|/=|-/|=|[1l|]-|/|-)$', '', t)
    if re.search(r'\d', t) and re.search(r'[^\W\d_]', t) and len(re.findall(r'\d', t)) >= 2 * len(re.findall(r'[^\W\d_]', t)): t = t.translate(DIG)
    t = re.sub(r'\s?[.=\-–]\s?00$', '', t) if re.search(r'\d\s?[.=\-–]\s?00$', t) else t
    if re.fullmatch(r'\d{1,3}([.,]\d{2,3})*[.,]\d{3}', t): return float(re.sub(r'\D', '', t))                  # 4.280 and 1.72,574 are thousands
    t = t.replace(',', ''); return float(t) if re.fullmatch(r'\d{1,9}(\.\d{1,2})?', t) else None


def show(v): return str(int(v)) if v == int(v) else f'{v:.2f}'


def size(t):
    """28/34, also when the slash was read as a 1 or lost"""
    m = re.fullmatch(r'(\w{2})\s*[/\-–xX×|]\s*(\w{2})', t); c = [(m[1], m[2])] if m else [(t[:2], t[2:])] if re.fullmatch(r'\w{4}', t) else [(t[:2], t[3:])] if re.fullmatch(r'\w{2}[1lI7]\w{2}', t) else []
    for a, b in c:
        a, b = a.translate(DIG), b.translate(DIG)
        if not m and len(t) == 4 and (int(a) % 2 or int(b) % 2 if a.isdigit() and b.isdigit() else True): continue      # 4753 is a design number, 2832 a size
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
                if r and a % r == 0 and a / r < 5000: e = edits(show(a / r), qs); e <= (1 if len(show(a / r)) < 5 else 2) and len(show(a / r)) > 1 and offer(base + e + rc, a / r, r, a, (i, i2), (j, j2))
                if q and qc == 0 and a % q == 0: e = edits(show(a / q), rs); e <= (1 if len(show(a / q)) < 5 else 2) and len(show(a / q)) > 1 and offer(base + e, q, a / q, a, (i, i2), (j, j2))
            if qc == rc == 0 and q >= 2 and r >= 5: e = edits(show(q * r), show(A[0][0])); e <= 2 and len(show(q * r)) >= 4 and offer(1 + e + .02 * i + .01 * (len(tok) - 1 - j2), q, r, q * r, (i, i2), (j, j2))
    if best is None and len(A) and A[0][0]:                                  # one number is unreadable or missing, but the division comes out even: hardly ever by chance
        for (v, vs, j, j2, vc) in N:
            q = A[0][0] / v if v else 0
            if vc or v < 12 or q != int(q) or not 1 <= q <= 9999: continue
            early = [i for i in range(j) if not (i == 0 and re.fullmatch(r'\W*\w{1,2}\W+', tok[i]))]
            if v >= 30 and j >= len(tok) - 2 and early:
                i = next((i for i in early if i + 1 < len(tok) and re.sub(r'\W', '', tok[i + 1]).lower() in UNIT), None)
                i = i if i is not None else next((i for i in early if re.search(r'\d', tok[i]) and size(tok[i]) is None or len(re.sub(r'\W', '', tok[i])) <= 3), None)
                i is not None and q < 1000 and offer(2.2, q, v, A[0][0], (i, i), (j, j2))
            elif len(N) == 1: offer(2.6, v, q, A[0][0], (j, j2), (len(tok), len(tok) - 1))
    return best if best and best[0] < 3.2 else None


def best_of(t):
    """the row's words -> (words before the amount, solution); the amount may be cut in two, or stuck to the rate"""
    while t and not re.search(r'\d', t[-1]) and len(t[-1]) <= 3: t = t[:-1]
    if len(t) < 2: return None
    H = [(t[:-1], t[-1], 0.)]; v = value(t[-1])
    if len(t) > 3 and re.fullmatch(r'[\d,]{1,4}', t[-2].translate(HIN)) and re.fullmatch(r'[\d,]{2,4}(\.\d\d)?(/-|/=|=)?', t[-1]): H.append((t[:-2], t[-2] + t[-1], .4))
    seen = [x for i, x in enumerate(t[:-1]) if value(x) is not None and size(x) is None and not (i == 0 and re.search(r'\W$', x))]
    if v and v == int(v) and len(show(v)) >= 4 and len(seen) < 2:                  # only when no other number could be the rate
        d = show(v); H += [(t[:-1] + [d[:c]], d[c:], .5) for c in range(1, len(d) - 1) if d[c] != '0' and len(d) - c >= len(d[:c])]
    for i, x in enumerate(t[:-1]):                                           # 140/15 for 140 115: a 1 taken for a slash
        z = re.fullmatch(r'(\d{1,4})/(\d{2,3})', x)
        if z and size(x) is None: H.append((t[:i] + [z[1], '1' + z[2]] + t[i + 1:-1], t[-1], .25))
    best = None
    for tok, am, c in H:
        if len(tok) < 2: continue
        q = solve(tok, am)
        if q and (best is None or q[0] + c < best[1][0]): best = (tok, (q[0] + c,) + q[1:])
    return best


def guess(tok, a):
    """a row whose sum does not work out is still shown, as it was read"""
    v = [value(t) for t in tok]; n = [i for i, x in enumerate(v) if x is not None]
    if not n: return 99, None, None, a, (-1, -1), (-1, -2)
    q = n[1] if len(n) > 1 and n[0] == 0 and v[0] <= 30 else n[0]; r = n[-1]
    return 99, v[q], v[r] if r > q else None, a, (q, q), (r, r) if r > q else (-1, -2)


def handbill(R):
    """rows of pieces -> dict(rows, y, checked, total) or None when the sums do not show a bill"""
    P = []; loose = []
    words = lambda q: re.sub(r'([^\W\d_]{2,})(\d{2,})(?=\s|$)', r'\1 \2', re.sub(r'(?i)(?<![\w/])(\d[\doO]{0,3})(pcs?|p|kgs?|mtr?|ltr|doz|dz|box|set|nos|pkt|bag|gm)(?![^\W\d_])', r'\1 \2 ', ' '.join(g.text for g in q).translate(HIN))).split()
    def try_row(r):
        t = words(r); last = value(r[-1].text) is not None; am = r[-1].text if last else t[-1]; tok = words(r[:-1]) if last else t[:-1]; return t, am, tok, best_of(t)
    skip = -1; join = {}; one = []
    for k, r in enumerate(R):
        if not r or k == skip: continue
        t = words(r)
        if len(t) < 2: continue
        t, am, tok, s = try_row(r)
        if k + 1 < len(R) and (s is None or s[1][0] >= .3) and len(t) >= 3 and len(words(R[k + 1])) <= 3:   # the amount was written a little lower and landed in a row of its own
            u = best_of(t + words(R[k + 1]))
            if u and u[1][0] < .3 and u[1][3] >= 100: s = u; skip = k + 1; join[k] = k + 1
        if len(r) < 2 and k not in join and not (s and s[1][0] < 1.3 and len(t) >= 4): continue             # a whole row in one piece must work out by itself
        if s: tok, s = s
        if s: P.append((k, tok, s)); one.append(value(am))
        elif (value(am) or 0) >= 100 and len(tok) >= 2: loose.append((k, tok, guess(tok, value(am))))
    while len(P) > 1 and one[-1] and abs(one[-1] - sum(p[2][3] for p in P[:-1])) < .01: P.pop(); one.pop()    # this is the total line, not an item
    cand = sum(len(r) >= 2 and value(r[-1].text) is not None and value(r[-1].text) >= 100 and len(' '.join(g.text for g in r).split()) >= 3 for r in R[P[0][0]:P[-1][0] + 1]) if P else 0
    if not P or len(P) < .6 * cand: return None
    if len(P) == 1:                                                         # one item only: it must work out exactly and its amount must be written again below as the total
        k, a = P[0][0], P[0][2][3]; e = join.get(k, k)
        head = len({m.lower() for r in R[max(0, k - 5):k] for g in r for m in HEAD3.findall(g.text)}) >= 2 or a >= 1000 and re.match(r'\W*1\s*[).:\]]\s*\S', ' '.join(g.text for g in R[k])) is not None     # or it stands under a printed heading, or was numbered 1)
        if P[0][2][0] >= .3 or a < 100 or not (head or any(value(w) == a for r in R[e + 1:] for w in ' '.join(g.text for g in r).split())): return None
    P = sorted(P + [o for o in loose if P[0][0] < o[0] < P[-1][0]], key=lambda p: p[0]); done = []; cur = []; at = {p[0]: p for p in P}; shut = None
    for k in range(P[0][0], min(len(R), P[-1][0] + 7)):                      # items end where their written sum stands; discounts, tax and parcel lines follow it, or a second bill on the same page
        if k in join.values(): continue
        t = sum(p[2][3] for p in cur)
        if len(cur) > 1 and any(value(w) == t for w in ' '.join(g.text for g in R[k]).split() + [g.text for g in R[k]]): done += cur; cur = []; shut = k
        elif k in at: cur.append(at[k])
    if done: P = done
    rows = []
    for n, (k, tok, (c, q, rt, a, x, y)) in enumerate(P, 1):
        sz = un = ''; it = []
        for i, w in enumerate(tok):
            if x[0] <= i <= x[1] or y[0] <= i <= y[1] or i == 0 < x[0] and re.fullmatch(r'\W*([\dSsIilO]{1,2}|\w)\W*', w) or not re.search(r'\w', w): continue          # the row's own number is not part of the item
            z = size(w) if not sz and not it else None; u = UNIT.get(re.sub(r'\W', '', w).lower())
            if z: sz = z
            elif u and not un and i == x[1] + 1: un = u
            elif i == x[1] + 1 and len(re.sub(r'\W', '', w)) <= 1: continue                  # a pen mark after the quantity
            else: it.append(w)
        rows.append([str(n), '' if q is None else show(q), un, sz, ' '.join(it), '' if rt is None else show(rt), show(a), c])
    S = sum(float(r[6]) for r in rows); end0 = join.get(P[-1][0], P[-1][0]); low = [v for r in R[end0 + 1:end0 + 5] for g in r for v in [value(g.text)] if v and v >= max(float(r[6]) for r in rows)]
    if not done and low and S not in low and not any(v * 10 == S for v in low):                       # the written total disagrees: is there exactly one row whose change makes everything fit?
        fit = []
        for v in low:
            for r, (k, tok, q) in zip(rows, P):
                if q[0] < .3: continue                                       # this row already multiplies out exactly as read: never touch it
                a = float(r[6]) + v - S; rt = float(r[5] or 0); raw = [re.sub(r'\D', '', t.translate(HIN).translate(DIG)) for t in tok if re.search(r'\d', t.translate(HIN))]
                if a <= 0 or edits(show(a), show(float(r[6]))) > 2 and q[0] < 99: continue
                if rt and a % rt == 0 and any(edits(show(a / rt), t) <= (0 if len(show(a / rt)) < 3 else 1) for t in raw): fit.append((r, show(a / rt), r[5], a))
                elif r[1] and a % float(r[1]) == 0 and any(edits(show(a / float(r[1])), t) <= (0 if len(show(a / float(r[1]))) < 3 else 1) for t in raw): fit.append((r, r[1], show(a / float(r[1])), a))
        if len(fit) == 1: r, r[1], r[5], a = fit[0]; r[6] = show(a); r[7] = 1.; S = sum(float(r[6]) for r in rows)
    Q = sum(float(r[1] or 0) for r in rows); total = S if done else None; end = shut if done else end0
    for k in range(end + 1, min(len(R), end + 5)):                                    # the total written below, read or nearly read
        for w in [g.text for g in R[k]] + [g.text.split()[-1] for g in R[k] if ' ' in g.text.strip()]:
            v = value(w)
            if v and (v == S or v * 10 == S or edits(show(v), show(S)) <= 1 and len(show(S)) >= 5 and all(r[7] < .85 for r in rows)): total = S; end = max(end, k)       # a total is only called right when it matches
            elif v and edits(show(v), show(S)) <= 2 and len(show(S)) >= 4: end = max(end, k)
            elif v and abs(v - Q) < .01: end = max(end, k)
    use = [j for j in range(8) if j == 7 or any(r[j] for r in rows)]; H = ['No', 'Qty', 'Unit', 'Size', 'Item', 'Rate', 'Amount']
    T = [[H[j] for j in use if j < 7]] + [[r[j] for j in use if j < 7] for r in rows]; f = [''] * len(T[0]); f[T[0].index('Qty')] = show(Q); f[-1] = show(S); f[0] = 'Total'; T.append(f)
    return dict(rows=T, first=P[0][0], last=end, total=total, sum=S, repaired=sum(.85 <= r[7] < 99 for r in rows), loose=sum(r[7] == 99 for r in rows))


HEAD3 = re.compile(r'(?i)\b(qty|quantity|rate|amount|price|total|pcs)\b|मात्रा|दर|रकम|राशि')


def fixes(t):
    """other ways to read one number: /- taken for a 1, letters that look like digits, zeros lost at the table's edge"""
    s = t.strip().translate(HIN); o = []
    m = re.fullmatch(r'(\d[\d,]*0|\d{1,3}5)[1lI|]([.\-_=,]*)', s)
    if m: o.append((m[1] + '/-', float(m[1].replace(',', ''))))
    if re.search(r'\d', s) and re.fullmatch(r'[\dGODoQlISsBbZz]+', s) and re.search(r'\D', s): d = s.replace('G', '0').translate(DIG); d.isdigit() and o.append((d, float(d)))
    if re.fullmatch(r'\d{2,6}', s): o += [(s + '0', float(s + '0'))] + ([(s + '00', float(s + '00'))] if s.endswith('0') else [])
    return o


def filled(T):
    """a table with at least one row of numbers, not only its printed heading"""
    return any(sum(value(str(c)) is not None for c in r) >= 2 for r in T)


def prove(T):
    """tables on printed forms: when quantity x rate = amount only just fails in a row and exactly one small change makes it right, that change is made"""
    if len(T) < 2: return T
    W = [[(c, k, w) for c, x in enumerate(r) for k, w in enumerate(str(x).split())] for r in T]; plain = lambda w: value(re.sub(r'(?i)(?<=\d)(pcs?|p|mtr|kg)?\.?$', '', w.translate(HIN)))
    good = lambda a, b, c: a and b and c and a >= 2 and b >= 5 and abs(a * b - c) < .01
    if not HEAD3.search(' '.join(str(x) for r in T[:8] for x in r)) and not any(good(*[plain(w[i + j][2]) for j in range(3)]) for w in W for i in range(len(w) - 2)): return T
    for r, w in zip(T, W):
        i = 0
        while i + 2 < len(w):
            q, m, a = (plain(w[i + j][2]) for j in range(3))
            if good(q, m, a): i += 3; continue
            o = [(j, s) for j in range(3) for s, v in fixes(w[i + j][2]) if (j == 1 or not s.endswith('/-') or j == 2) and good(*[v if k == j else (q, m, a)[k] for k in range(3)])]
            if q and a and m and not o and a % q == 0 and a / q >= 20 and len(show(a / q)) >= 3 and edits(show(a / q), show(m)) == 1 and len(show(a / q)) == len(show(m)): o = [(1, show(a / q))]
            if len(o) == 1 and max(q or 0, 2) < 10000:
                j, s = o[0]; c, k, _ = w[i + j]; x = str(r[c]).split(); x[k] = s; r[c] = ' '.join(x); w[i + j] = (c, k, s); i += 3
            else: i += 1
    return T
