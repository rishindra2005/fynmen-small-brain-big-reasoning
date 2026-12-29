"""Own puzzle generators with solver-written short traces. Every function returns (question, answer, answer_type, trace[, truth]).
`truth`, when given, is computed by a different method than the trace and must equal the answer."""
import itertools, math, random, datetime as dt
from fractions import Fraction as Fr
R = random.Random(0); ch, ri, sm = R.choice, R.randint, R.sample
N = "Aarav Aditi Aditya Ananya Arjun Asha Bhavna Dev Divya Diya Farhan Fatima Gaurav Gauri Harini Harsh Imran Isha Ishaan Kabir Karthik Kavya Lakshmi Leela Manav Meera Neha Nikhil Nisha Omkar Pooja Pranav Priya Rahul Ravi Riya Rohan Sanjay Shreya Siddharth Sneha Suresh Swati Tanvi Tara Tarun Varun Vikram Yash Zoya John Maria Wei Omar Elena Lucas Hana Peter Grace Ivan".split()
MALE = "Aarav Aditya Arjun Dev Farhan Gaurav Harsh Imran Ishaan Kabir Karthik Manav Nikhil Omkar Pranav Rahul Ravi Rohan Sanjay Siddharth Suresh Tarun Varun Vikram Yash".split()
FEM = "Aditi Ananya Asha Bhavna Divya Diya Fatima Gauri Harini Isha Kavya Lakshmi Leela Meera Neha Nisha Pooja Priya Riya Shreya Sneha Swati Tanvi Tara Zoya".split()
H = dict(name="Answer with just the name.", integer="Answer with just the integer.", decimal="Answer with just the number, rounded to 2 decimal places if needed.",
         day="Answer with just the day of the week.", direction="Answer with just the direction (e.g. North, South-West).", word="Answer with just the word.",
         sequence="Answer with just the term, no spaces.", time="Answer in 24-hour HH:MM format.")
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(); D3 = [d[:3] for d in DAYS]
def ands(x): x = list(map(str, x)); return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]
def order(n): return {1: "1st", 2: "2nd", 3: "3rd"}.get(n if n < 20 else 0, f"{n}" + ({1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th") if n % 100 not in (11, 12, 13) else "th"))
def num(x): x = Fr(x); return str(x.numerator) if x.denominator == 1 else f"{float(x):.2f}".rstrip("0").rstrip(".")
def L(i): return chr(65 + (i - 1) % 26)
def P(c): return ord(c) - 64
class Skip(Exception): pass

# ---------- harder versions of the kit families ----------
SCH = [("exam", "students", "writes the {} exam", "the {} exam", "subject", "Chemistry Geography Hindi Maths Physics English History Biology".split(), "Which exam does {} write?"),
       ("meeting", "managers", "has the meeting about {}", "the {} meeting", "topic", "Budget Hiring Marketing Sales Security Training Design Logistics".split(), "Which meeting does {} have?"),
       ("class", "friends", "attends the {} class", "the {} class", "class", "Chess Cooking Dance Drama Music Painting Pottery Yoga".split(), "Which class does {} attend?")]
CITY = "Bhopal Chennai Delhi Jaipur Kolkata Mumbai Pune Kochi".split()
def h_scheduling(n=None):
    n = n or ch([4, 5, 5, 6, 6, 7]); ev, ppl, vb, ref, kind, items, wq = ch(SCH); names = sm(N, n); its = sorted(sm(items, n)); cities = sorted(sm(CITY, n)) if R.random() < .6 else []
    cats = [names, its] + ([cities] if cities else []); pos = {}
    for c in cats:
        for x, d in zip(c, sm(range(n), n)): pos[x] = d
    lab = {x: f"{x}'s {ev}" for x in names}; lab.update({x: ref.format(x) for x in its}); lab.update({x: f"the {ev} in {x}" for x in cities})
    allx = [x for c in cats for x in c]; cat = {x: i for i, c in enumerate(cats) for x in c}; C = []
    for a, b in itertools.permutations(allx, 2):
        d = pos[a] - pos[b]
        if d == 0 and cat[a] < cat[b]:
            C.append(((a, b), lambda i, j: i == j, (f"{a} {vb.format(b)}." if cat[a] == 0 and cat[b] == 1 else f"{lab[a][0].upper()+lab[a][1:]} is in {b}."), 3))
        if d == 1: C.append(((a, b), lambda i, j: i == j + 1, f"{lab[a]} is on the day immediately after {lab[b]}.", 2))
        if d == -1: C.append(((a, b), lambda i, j: i == j - 1, f"{lab[a]} is on the day immediately before {lab[b]}.", 2))
        if d > 0: C.append(((a, b), lambda i, j: i > j, f"{lab[a]} is some time after {lab[b]}.", 1))
        if abs(d) > 2 or abs(d) == 2 and a < b: C.append(((a, b), lambda i, j, k=abs(d): abs(i - j) == k, f"There {'is' if abs(d)==2 else 'are'} exactly {['', '', 'one day', 'two days', 'three days', 'four days', 'five days'][abs(d)]} between {lab[a]} and {lab[b]}.", 1))
    for a in allx:
        C.append(((a,), lambda i, p=pos[a]: i == p, f"{lab[a]} is on {DAYS[pos[a]]}.", 1)); o = ch([d for d in range(n) if d != pos[a]])
        C.append(((a,), lambda i, o=o: i != o, f"{lab[a]} is not on {DAYS[o]}.", 1))
    def solve(cl, tr=None):
        dom = {x: set(range(n)) for x in allx}; sd = lambda s: "/".join(D3[d] for d in sorted(s))
        def note(xs, why):
            if tr is not None: tr.append(f"{why}: " + ", ".join(f"{x} {'=' if len(dom[x])==1 else 'in'} {sd(dom[x])}" for x in xs) + ".")
        while True:
            best = None
            for k, (v, f, _, _) in cl:
                new = {}
                if len(v) == 1: new[v[0]] = {i for i in dom[v[0]] if f(i)}
                else:
                    new[v[0]] = {i for i in dom[v[0]] if any(f(i, j) for j in dom[v[1]])}; new[v[1]] = {j for j in dom[v[1]] if any(f(i, j) for i in dom[v[0]])}
                g = [x for x in v if new[x] != dom[x]]
                if g:
                    s = (max(len(new[x]) == 1 for x in g), sum(len(dom[x]) - len(new[x]) for x in g))
                    if best is None or s > best[0]: best = (s, k, new, g)
            if best is None or not best[0][0]:   # a day left for only one item of its kind
                hit = None
                for c in cats:
                    for d in range(n):
                        w = [x for x in c if d in dom[x]]
                        if len(w) == 1 and len(dom[w[0]]) > 1: hit = (w[0], d); break
                    if hit: break
                if hit: dom[hit[0]] = {hit[1]}; note([hit[0]], f"only one left for {D3[hit[1]]}"); best = "x"
                elif best is None: break
            if best != "x":
                _, k, new, g = best; dom.update(new); note(g, f"c{k}")
            ch_ = True
            while ch_:
                ch_ = False
                for x in allx:
                    if len(dom[x]) == 1:
                        for y in cats[cat[x]]:
                            if y != x and dom[x] <= dom[y]:
                                dom[y] = dom[y] - dom[x]
                                if len(dom[y]) == 1: ch_ = True; note([y], "left")
        return dom
    C = [(c[0], c[1], c[2][0].upper() + c[2][1:], c[3]) for c in C]; R.shuffle(C); cl = []
    C.sort(key=lambda c: -c[3] * R.random())
    for c in C:
        cl.append(c)
        if len(cl) >= n and all(len(s) == 1 for s in solve(list(enumerate(cl, 1))).values()): break
        if len(cl) > 3 * n + 4: raise Skip
    for c in list(cl):
        if len(cl) > n and R.random() < .85:
            t = [x for x in cl if x is not c]
            if all(len(s) == 1 for s in solve(list(enumerate(t, 1))).values()): cl = t
    R.shuffle(cl); tr = []; dom = solve(list(enumerate(cl, 1)), tr)
    if any(dom[x] != {pos[x]} for x in allx): raise Skip
    q = f"{ands(names)} are {['', '', '', 'three', 'four', 'five', 'six', 'seven'][n]} {ppl}. Each of them has exactly one {ev} this week, and no two are on the same day; the days are the {['', '', '', 'three', 'four', 'five', 'six', 'seven'][n]} days from Monday to {DAYS[n-1]}. Each has a different {kind}: {ands(its)}." + (f" Each is in a different city: {ands(cities)}." if cities else "")
    q += "\nClues:\n" + "\n".join(f"{i}. {c[2]}" for i, c in enumerate(cl, 1)) + "\n"; x = ch(names); it = next(i for i in its if pos[i] == pos[x]); z = R.random()
    tr = ["Days " + "/".join(D3[:n]) + "; one item of each kind per day."] + tr
    if z < .35: return q + f"On which day is {lab[x]}? " + H["day"], DAYS[pos[x]], "day", "\n".join(tr + [f"{x} = {D3[pos[x]]}."])
    if z < .7: return q + f"{wq.format(x)} " + H["word"], it, "word", "\n".join(tr + [f"{x} = {D3[pos[x]]}, {it} = {D3[pos[x]]}."])
    return q + f"Whose {ev} is on {DAYS[pos[x]]}? " + H["name"], x, "name", "\n".join(tr + [f"{D3[pos[x]]} = {x}."])

def h_seating(n=None):
    n = n or ch([6, 7, 7, 8, 8, 9]); nm = sm(N, n); circ = R.random() < .5; pos = dict(zip(nm, sm(range(1, n + 1), n))); C = []
    left = lambda i, j: (i - j) % n if circ else j - i     # how many places i is to the left of j (circle: clockwise = left)
    W = {1: "immediately", 2: "second", 3: "third", 4: "fourth"}
    for a, b in itertools.permutations(nm, 2):
        k = left(pos[a], pos[b])
        if 1 <= k <= 3 + (n > 7): C.append(((a, b), lambda i, j, k=k: left(i, j) == k, ch([f"{a} sits {W[k]} to the left of {b}.", f"{b} sits {W[k]} to the right of {a}."]), 3))
        adj = (lambda i, j: abs(i - j) in (1, n - 1)) if circ else (lambda i, j: abs(i - j) == 1)
        if a < b and adj(pos[a], pos[b]): C.append(((a, b), adj, ch([f"{a} and {b} sit next to each other.", f"{a} is an immediate neighbour of {b}."]), 2))
        if a < b and not adj(pos[a], pos[b]): C.append(((a, b), lambda i, j, f=adj: not f(i, j), f"{a} and {b} are not neighbours.", .5))
        if circ and n % 2 == 0 and a < b and abs(pos[a] - pos[b]) == n // 2: C.append(((a, b), lambda i, j: abs(i - j) == n // 2, f"{a} sits directly opposite {b}.", 3))
        if not circ and a < b and abs(pos[a] - pos[b]) > 2: C.append(((a, b), lambda i, j, k=abs(pos[a] - pos[b]): abs(i - j) == k, f"There are exactly {abs(pos[a]-pos[b])-1} people between {a} and {b}.", 2))
    if not circ:
        for a in nm:
            p = pos[a]; C.append(((a,), lambda i, p=p: i == p, f"{a} sits {'at the extreme left end' if p == 1 else 'at the extreme right end' if p == n else order(p) + ' from the left end'}." if p <= n // 2 or p == n else f"{a} sits {order(n+1-p)} from the right end.", .8))
            if 1 < p < n: C.append(((a,), lambda i: 1 < i < n, f"{a} does not sit at either end.", .5))
    C.sort(key=lambda c: -c[3] * R.random())
    def solve(cl, tr=None):
        cl = list(enumerate(cl, 1)); at = {}
        if circ: a = max(nm, key=lambda x: sum(x in c[0] for _, c in cl)); at[a] = 1; tr is not None and tr.append(f"Circle, so put {a} in seat 1; clockwise = left.")
        elif tr is not None: tr.append(f"Seats 1 to {n} from the left end.")
        while len(at) < n:
            free = [s for s in range(1, n + 1) if s not in at.values()]; best = None
            for x in nm:
                if x in at: continue
                bad = {}
                for k, (v, f, *_) in cl:
                    if x not in v: continue
                    for s in free:
                        if s in bad: continue
                        if len(v) == 1: good = f(s)
                        else:
                            y = v[1] if v[0] == x else v[0]; opt = [at[y]] if y in at else [t for t in free if t != s]
                            good = any(f(s, t) if v[0] == x else f(t, s) for t in opt)
                        if not good: bad[s] = k
                can = [s for s in free if s not in bad]
                if len(can) == 1:
                    sc = (len(set(bad.values())), len(bad))
                    if best is None or sc < best[0]: best = (sc, x, can[0], bad)
                if not can: return None
            if not best: return None
            _, x, s, bad = best; at[x] = s
            if tr is not None:
                one = [k for k in sorted(set(bad.values())) if len([1 for s_ in bad if bad[s_] == k]) == len(free) - 1 and any(y in at and y != x for y in cl[k-1][1][0])]
                if not bad: tr.append(f"Last free: {x} = {s}.")
                elif one: k = one[0]; o = [y for y in cl[k-1][1][0] if y != x][0]; tr.append(f"c{k} ({o}={at[o]}): {x} = {s}.")
                else:
                    g = {}; [g.setdefault(k, []).append(z) for z, k in sorted(bad.items())]
                    tr.append(f"{x}: free {','.join(map(str, free))}; " + "; ".join(f"c{k} rules out {','.join(map(str, v))}" for k, v in sorted(g.items())) + f"; so {x} = {s}.")
        return at
    cl = []
    for c in C:
        cl.append(c)
        if len(cl) >= n - 2 and solve(cl): break
        if len(cl) > 2 * n + 2: raise Skip
    for c in list(cl):
        t = [x for x in cl if x is not c]
        if len(cl) > n - 2 and R.random() < .9 and solve(t): cl = t
    R.shuffle(cl); tr = []; at = solve(cl, tr)
    if not at: raise Skip
    if circ: r = pos[next(x for x in at if at[x] == 1)] - 1; truth = {x: (pos[x] - 1 - r) % n + 1 for x in nm}
    else: truth = pos
    if at != truth: raise Skip   # not unique for this solver
    inv = {s: x for x, s in at.items()}; tr.append("Order: " + " ".join(f"{s}:{inv[s]}" for s in range(1, n + 1)) + ".")
    q = (f"{ands(nm)} are sitting around a circular table, equally spaced and all facing the centre. Left and right are from each person's own point of view." if circ else f"{ands(nm)} sit in a straight line of {n} seats, all facing {ch(['north','south'])}. Left and right are from the point of view of the people seated.") + "\n\n" + "\n".join(f"{i}. {c[2]}" for i, c in enumerate(cl, 1)) + "\n\n"
    x = ch(nm); k = ch([1, 2, 3]); side = ch(["left", "right"])
    if circ or R.random() < .5:
        s = at[x] + (k if (side == "left") == circ else -k); s = (s - 1) % n + 1 if circ else s
        if not 1 <= s <= n: raise Skip
        return q + f"Who sits {W[k]} to the {side} of {x}? " + H["name"], inv[s], "name", "\n".join(tr + [f"{x} is in {at[x]}; {k} to the {side} is seat {s}: {inv[s]}."])
    p = ri(1, n); return q + f"Who sits {order(p)} from the right end? " + H["name"], inv[n + 1 - p], "name", "\n".join(tr + [f"{order(p)} from the right is seat {n+1-p}: {inv[n+1-p]}."])

DIR4 = ["North", "East", "South", "West"]; V4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]
def dname(x, y): return ("North" if y > 0 else "South" if y < 0 else "") + ("-" if x and y else "") + ("East" if x > 0 else "West" if x < 0 else "")
def h_direction():
    a = ch(N); k = ri(5, 11); d = ri(0, 3); x = y = 0; s0 = d; q = ""; tr = ["Start (0, 0); North +y, East +x."]
    for i in range(k):
        m = ri(1, 15)
        if i == 0: q += ch([f"{a} starts from home and walks {m} km towards the {DIR4[d]}.", f"Starting at a park gate, {a} walks {m} km {DIR4[d].lower()}wards."])
        else:
            t = ch([1, 1, -1, -1, 2]); d = (d + t) % 4; w = {1: "right", -1: "left", 2: "around"}[t]; q += ch([f" Then {a} turns {w} and walks {m} km.", f" {a} turns {w} and goes {m} km."])
        x += V4[d][0] * m; y += V4[d][1] * m; tr.append(f"{DIR4[d]} {m}: ({x}, {y}).")
    if x == y == 0: raise Skip
    r = math.isqrt(x * x + y * y)
    if r * r == x * x + y * y and R.random() < .8: return q + f" What is the straight-line distance (in km) between {a}'s final position and the starting point? " + H["integer"], str(r), "integer", "\n".join(tr + [f"Distance = sqrt({x*x} + {y*y}) = {r}."])
    if R.random() < .3: return q + f" Which direction is {a} facing at the end? " + H["direction"], DIR4[d], "direction", "\n".join(tr + [f"Last walk was {DIR4[d]}."])
    return q + f" In which direction is {a}'s final position from the starting point? " + H["direction"], dname(x, y), "direction", "\n".join(tr + [f"({x}, {y}) is {dname(x, y)} of the start."])

REL = "father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law"
def h_blood():
    m, f = sm(MALE, 12), sm(FEM, 12); sex, sp, par = {}, {}, {}
    def new(s): x = (m if s else f).pop(); sex[x] = s; return x
    def kids(a, b, k): out = []; [out.append(new(R.random() < .5)) or par.__setitem__(out[-1], (a, b)) for _ in range(k)]; return out
    def wed(x): y = new(not sex[x]); sp[x] = y; sp[y] = x; return y
    a = new(True); b = wed(a); g2 = kids(a, b, ri(2, 3)); 
    for x in g2:
        if R.random() < .75: y = wed(x); g3 = kids(x, y, ri(1, 2)); [wed(z) for z in g3 if R.random() < .25]
    P_ = lambda x: par.get(x, ()); sib = lambda x, y: x != y and P_(x) and P_(x) == P_(y)
    def rel(x, y):
        s = sex[x]; g = lambda p, q: p if s else q
        if sp.get(x) == y: return g("husband", "wife")
        if x in P_(y): return g("father", "mother")
        if y in P_(x): return g("son", "daughter")
        if sib(x, y): return g("brother", "sister")
        if any(x in P_(p) for p in P_(y)): return g("grandfather", "grandmother")
        if any(y in P_(p) for p in P_(x)): return g("grandson", "granddaughter")
        if any(sib(x, p) or sib(sp.get(x), p) for p in P_(y)): return g("uncle", "aunt")
        if any(sib(y, p) or sib(sp.get(y), p) for p in P_(x)): return g("nephew", "niece")
        if any(sib(p, q) for p in P_(x) for q in P_(y)): return "cousin"
        if y in sp and x in P_(sp[y]): return g("father-in-law", "mother-in-law")
        if x in sp and y in P_(sp[x]): return g("son-in-law", "daughter-in-law")
        if sib(x, sp.get(y)) or sib(sp.get(x), y): return g("brother-in-law", "sister-in-law")
    E = {x: [y for y in sex if y != x and rel(x, y) in ("husband", "wife", "father", "mother", "son", "daughter", "brother", "sister")] for x in sex}
    ln = ri(4, 7); path = [ch(list(sex))]
    while len(path) < ln:
        o = [y for y in E[path[-1]] if y not in path and rel(path[0], y)]
        if not o: raise Skip
        path.append(ch(o))
    s, e = path[0], path[-1]; st = [];  tr = ["Chain: " + " - ".join(path) + "."]
    for x, y in zip(path, path[1:]): u, v = ch([(x, y), (y, x)]); st.append(ch([f"{u} is {v}'s {rel(u, v)}.", f"{u} is the {rel(u, v)} of {v}."]))
    known = " ".join(st)
    if not any(z.startswith(s + " is") for z in st): st.append(f"{s} is {'male' if sex[s] else 'female'}.")
    for y, z in zip(path[1:], path[2:]): tr.append(f"{s} is {y}'s {rel(s, y)}; {y} is {z}'s {rel(y, z)}; so {s} is {z}'s {rel(s, z)}.")
    # sibling statements do not fix shared parents in-law edge cases; the assumption line below matches the kit
    R.shuffle(st); r = rel(s, e)
    return "In a family, the following is known. " + " ".join(st) + f" Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or half-relations, and there are no family links other than those implied by the statements. How is {s} related to {e}? Complete the sentence \"{s} is {e}'s ____.\" Choose one word from: {REL}. " + H["word"], r, "word", "\n".join(tr)

def h_series():
    k = ri(1, 8); n = ri(6, 8)
    if k == 1:
        a, d, e, c = ri(1, 20), ri(1, 9), ri(1, 5), ri(1, 4); t = [a]; D = [d]; dd = e
        for _ in range(n - 1): t.append(t[-1] + D[-1]); D.append(D[-1] + dd); dd += c
        D = D[:n-1]; E_ = [y - x for x, y in zip(D, D[1:])]; f = lambda i: f"Differences: {', '.join(map(str, D[:-1]))}.\nSecond differences: {', '.join(map(str, E_[:-1]))}, rising by {c}.\nNext second difference {E_[-1]}, next difference {D[-2]} + {E_[-1]} = {D[-1]}.\n{t[-2]} + {D[-1]} = {t[-1]}."
    elif k == 2:
        a, m, c = ri(1, 6), ri(2, 4), ri(-5, 9) or 1; t = [a]
        for _ in range(n - 2): t.append(t[-1] * m + c)
        f = lambda i: f"Rule: x{m} then {'+' if c>0 else '-'} {abs(c)}.\nCheck: {t[0]} x {m} {'+' if c>0 else '-'} {abs(c)} = {t[1]}; {t[1]} x {m} {'+' if c>0 else '-'} {abs(c)} = {t[2]}.\n{t[-2]} x {m} = {t[-2]*m}; {'+' if c>0 else '-'} {abs(c)} gives {t[-1]}."
    elif k == 3:
        a, b = ri(1, 9), ri(2, 12); t = [a, b]
        for _ in range(n - 2): t.append(t[-1] + t[-2])
        f = lambda i: f"Each term is the sum of the previous two: {t[0]} + {t[1]} = {t[2]}, {t[1]} + {t[2]} = {t[3]}.\n{t[-3]} + {t[-2]} = {t[-1]}."
    elif k == 4:
        c, s = ri(-6, 9), ri(1, 5); t = [i ** 3 + c for i in range(s, s + n - 1)]; sg = f"{'+' if c>=0 else '-'} {abs(c)}"
        f = lambda i: f"Compare with cubes: {t[0]} = {s}^3 {sg}, {t[1]} = {s+1}^3 {sg}, {t[2]} = {s+2}^3 {sg}.\nNext: {s+n-2}^3 {sg} = {(s+n-2)**3} {sg} = {t[-1]}."
    elif k == 5:
        a, b, d, e = ri(1, 30), ri(20, 60), ri(2, 9), ri(-7, -2); n = ri(7, 10); t = [a + d * (i // 2) if i % 2 == 0 else b + e * (i // 2) for i in range(n)]; s = t[(n-1) % 2::2]
        f = lambda i: f"Two series interleaved.\nOdd positions: {', '.join(map(str, t[0:-1:2]))} (+{d}).\nEven positions: {', '.join(map(str, t[1:-1:2]))} ({e}).\nNext is in the {'odd' if n%2 else 'even'} series: {s[-2]} {'+ '+str(d) if n%2 else '- '+str(-e)} = {t[-1]}."
    elif k == 6:
        s = ri(1, 6); t = [i * (i + 1) for i in range(s, s + n)]; f = lambda i: f"Products of neighbours: {t[0]} = {s}x{s+1}, {t[1]} = {s+1}x{s+2}, {t[2]} = {s+2}x{s+3}.\nNext: {s+n-1} x {s+n} = {t[-1]}."
    elif k == 7:
        a, p, m = ri(2, 9), ri(2, 9), 2; t = [a]
        for i in range(n - 1): t.append(t[-1] + p if i % 2 == 0 else t[-1] * m)
        f = lambda i: f"Alternate + {p} and x 2: {t[0]} + {p} = {t[1]}, {t[1]} x 2 = {t[2]}, {t[2]} + {p} = {t[3]}.\nNext step is {'+ '+str(p) if n%2==0 else 'x 2'}: {t[-2]} {'+ '+str(p) if n%2==0 else 'x 2'} = {t[-1]}."
    else:
        a = ri(1, 26); D = [ri(1, 3)]; e = ri(1, 3); u = [a]
        for _ in range(n - 1): u.append(u[-1] + D[-1]); D.append(D[-1] + e)
        t = [L(x) for x in u]; pr = [(x - 1) % 26 + 1 for x in u]
        q = ch(["Find the next term of the letter series: ", "Which letter comes next: "]) + ", ".join(t[:-1]) + ", ? " + H["sequence"]
        return q, t[-1], "sequence", f"Positions: {', '.join(f'{c}={p}' for c, p in zip(t[:-1], pr))}.\nSteps (wrap after 26): {', '.join('+'+str(d) for d in D[:n-2])}, so next +{D[n-2]}.\n{pr[-2]} + {D[n-2]} = {pr[-2]+D[n-2]}" + (f", minus {(pr[-2]+D[n-2]-1)//26*26} = {pr[-1]}" if pr[-2] + D[n-2] > 26 else "") + f", which is {t[-1]}."
    return ch(["Find the next term of the sequence: ", "What comes next in the series ", "Which number should replace the question mark: "]) + ", ".join(map(str, t[:-1])) + ", ? " + H["integer"], str(t[-1]), "integer", f(0)

WORDS = "TRAIN PLANET SILVER GARDEN MARKET BRIDGE CAMERA DOCTOR ENGINE FLOWER GUITAR HAMMER ISLAND JACKET KITTEN LEMON MONKEY NUMBER ORANGE PENCIL QUEEN ROCKET SCHOOL TEMPLE WINDOW YELLOW ZEBRA CANDLE BASKET DRAGON FOREST HONEY MIRROR POCKET RIVER STONE TIGER VALLEY WINTER CLOUD".split()
def _pairs(w, u): return ", ".join(f"{a}->{b} ({(P(b)-P(a)+12)%26-12:+d})" for a, b in zip(w, u))
def h_coding():
    w, v = sm(WORDS, 2); k = ri(1, 5)
    if k == 5:
        a, b = ri(2, 4), ri(-3, 6); q = f"In a certain code, a word is coded as one number calculated from its letters using alphabet positions (A=1, ..., Z=26). {w} = {sum(map(P,w))*a+b*len(w)} and {v} = {sum(map(P,v))*a+b*len(v)}. The rule is: multiply the sum of the letter values by {a}, then {'add' if b>=0 else 'subtract'} {abs(b)} for every letter. "
        u = ch([x for x in WORDS if x not in (w, v)]); s = 0; st = []
        for c in u: s += P(c); st.append(f"{c}={P(c)} ({s})")
        r = s * a + b * len(u); return q + f"What number is {u} coded as? " + H["integer"], str(r), "integer", f"Running sum: {', '.join(st)}.\n{s} x {a} = {s*a}.\n{len(u)} letters x {b} = {b*len(u)}.\n{s*a} {'+' if b>=0 else '-'} {abs(b*len(u))} = {r}."
    a, b = ri(1, 6), -ri(1, 5); d = ch([1, 2, -1]); a0 = ri(-4, 5); n = max(len(w), len(v)); sh = [a0 + d * i for i in range(n)] if k == 1 else [a if i % 2 == 0 else b for i in range(n)]
    ap = lambda s, f: ", ".join(f"{c}{x:+d}={L(P(c)+x)}" for c, x in zip(s, f)); df = lambda x, y: (P(y) - P(x) + 12) % 26 - 12
    if k <= 2:
        en = lambda s: "".join(L(P(c) + x) for c, x in zip(s, sh)); rule = f"the shift starts at {a0:+d} and changes by {d:+d} each letter" if k == 1 else f"shifts alternate {a:+d}, {b:+d}"
        t1 = f"Compare {w} with {en(w)}: {_pairs(w, en(w))}."; t2 = f"Shifts for {len(v)} letters: {', '.join(f'{x:+d}' for x in sh[:len(v)])}.\n{ap(v, sh)}."
    elif k == 3:
        en = lambda s: "".join(L(P(c) + a) for c in s[::-1]); rule = f"reverse the word, then shift every letter {a:+d}"
        t1 = f"Compare {w} with {en(w)}: {_pairs(w, en(w))}. No pattern.\nReverse {w}: {w[::-1]}.\nCompare {w[::-1]} with {en(w)}: {_pairs(w[::-1], en(w))}. Constant."; t2 = f"Reverse {v}: {v[::-1]}.\n{ap(v[::-1], [a]*len(v))}."
    else:
        en = lambda s: "".join(L(27 - P(c) + a) for c in s); m = 27 + a; S = [P(x) + P(y) for x, y in zip(w, en(w))]; rule = f"code position = {m} - letter position (opposite letter, then {a:+d})"
        t1 = f"Compare {w} with {en(w)}: {_pairs(w, en(w))}. No pattern.\nSums of positions: {', '.join(f'{x}{P(x)}+{y}{P(y)}={z}' + ('' if z == m else f'+26={z+26}') for x, y, z in zip(w, en(w), S))}. Constant {m}."
        t2 = ", ".join(f"{m}-{P(c)}={m-P(c)}" + (f"-26={m-P(c)-26}" if m - P(c) > 26 else "") + f" {L(m-P(c))}" for c in v) + "."
    if k == 2 and a - b in (0,): raise Skip
    u = en(v); return f"In a code language, {w} is written as {en(w)}. Using the same rule, how is {v} written? " + H["sequence"], u, "sequence", f"{t1}\nRule: {rule}.\n{t2}\nCode: {u}."

MON = "January February March April May June July August September October November December".split()
def h_calendar():
    if R.random() < .5:
        a = dt.date(ri(1950, 2040), ri(1, 12), ri(1, 28)); b = a + dt.timedelta(days=ri(400, 6000)); f = lambda d: f"{d.day} {MON[d.month-1]} {d.year}"
        y = b.year - a.year; mid = dt.date(b.year, a.month, a.day)
        if mid > b: y -= 1; mid = dt.date(b.year - 1, a.month, a.day)
        lp = (mid - a).days - 365 * y; ly = [z for z in range(a.year, mid.year + 1) if z % 4 == 0 and (z % 100 or z % 400 == 0) and a < dt.date(z, 2, 29) <= mid]
        r1 = (y + lp) % 7; tr = [f"{f(a)} to {f(mid)}: {y} years, 29 Feb in {', '.join(map(str, ly)) or 'none'} ({lp}).", f"Odd days {y} + {lp} = {y+lp}; mod 7 = {r1}."]; c, tot, st = mid, 0, []
        while (c.year, c.month) != (b.year, b.month):
            nx = dt.date(c.year + (c.month == 12), c.month % 12 + 1, 1); z = (nx - c).days; tot += z; st.append(str(z)); c = nx
        # days left in the first month, whole months, then the day of the last month
        st = []; c = mid
        while (c.year, c.month) != (b.year, b.month):
            nx = dt.date(c.year + (c.month == 12), c.month % 12 + 1, 1); ml = (nx - dt.date(c.year, c.month, 1)).days; st.append(f"{ml}-{c.day}={ml-c.day} (rest of {MON[c.month-1][:3]})" if c == mid else f"{ml} ({MON[c.month-1][:3]})"); c = nx
        tot = (b - mid).days; st.append(f"{b.day} ({MON[b.month-1][:3]})" if st else f"{b.day}-{mid.day}={tot}"); tr += [f"{f(mid)} to {f(b)}: {' + '.join(st)}" + (f" = {tot}" if len(st) > 1 else "") + f". {tot} mod 7 = {tot%7}.", f"Total {r1} + {tot%7} = {r1+tot%7}; mod 7 = {(r1+tot%7)%7}.", f"{DAYS[a.weekday()]} + {(r1+tot%7)%7} = {DAYS[(a.weekday()+r1+tot%7)%7]}."]
        return f"If {f(a)} was a {DAYS[a.weekday()]}, what day of the week is {f(b)}? Use the Gregorian calendar. " + H["day"], DAYS[(a.weekday()+r1+tot%7)%7], "day", "\n".join(tr), DAYS[b.weekday()]
    k = ri(3, 5); t = ri(300, 700); hm = lambda x: f"{x//60%24:02d}:{x%60:02d}"; q = f"{ch(N)} starts work at {hm(t)}."; tr = []
    for i in range(k):
        d = 5 * ri(3, 40); q += f" {['Task','Break','Task','Meeting','Call'][i]} {i+1} takes {d//60} hours {d%60} minutes."; tr.append(f"{hm(t)} + {d//60}h{d%60:02d} = {hm(t+d)}."); t += d
    return q + " Each starts as soon as the previous one ends. At what time does the last one end? " + H["time"], hm(t), "time", "\n".join(tr)

def h_arith():
    k = ri(1, 6); a, b = sm(N, 2)
    if k == 1:
        cp = 20 * ri(5, 200); m, d1, d2 = 5 * ri(4, 14), 5 * ri(1, 5), 5 * ri(1, 4); mp = Fr(cp * (100 + m), 100); s1 = mp * (100 - d1) / 100; s2 = s1 * (100 - d2) / 100; pr = s2 - cp
        if pr <= 0: raise Skip
        return f"{a} buys an item for ₹{cp:,}, marks it {m}% above cost and gives successive discounts of {d1}% and {d2}%. What is the profit in rupees? " + H["decimal"], num(pr), "decimal", f"Marked = {cp} x {num(Fr(100+m,100))} = {num(mp)}.\nAfter {d1}%: {num(mp)} x {num(Fr(100-d1,100))} = {num(s1)}.\nAfter {d2}%: {num(s1)} x {num(Fr(100-d2,100))} = {num(s2)}.\nProfit = {num(s2)} - {cp} = {num(pr)}."
    if k == 2:
        x, y, z = sm([6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36], 3); r = Fr(1, x) + Fr(1, y) - Fr(1, z)
        if r <= 0: raise Skip
        l = math.lcm(x, y, z); return f"Pipes A and B fill a tank in {x} and {y} hours, and pipe C empties it in {z} hours. If all three are open, how many hours does it take to fill the empty tank? " + H["decimal"], num(1 / r), "decimal", f"Take {l} units.\nA {l//x}, B {l//y}, C -{l//z} units per hour; net {l//x+l//y-l//z}.\n{l} / {l//x+l//y-l//z} = {num(1/r)}."
    if k == 3:
        l1, l2, s1, s2 = 10*ri(8, 30), 10*ri(8, 30), 18*ri(2, 6), 18*ri(1, 5); o = R.random() < .5 or s1 == s2; s = s1 + s2 if o else abs(s1 - s2); v = Fr(s * 5, 18); t = Fr(l1 + l2) / v
        return f"Two trains {l1} m and {l2} m long run at {s1} km/h and {s2} km/h in {'opposite directions' if o else 'the same direction'} on parallel tracks. In how many seconds do they completely cross each other? " + H["decimal"], num(t), "decimal", f"Relative speed = {s1} {'+' if o else '-'} {s2} = {s1+s2 if o else s1-s2} km/h, i.e. {num(v)} m/s.\nDistance = {l1} + {l2} = {l1+l2} m.\n{l1+l2} / {num(v)} = {num(t)}."
    if k == 4:
        p, r = 1000 * ri(2, 40), ch([5, 10, 20]); x = Fr(p); tr = []
        for i in range(3): z = x * r / 100; tr.append(f"Year {i+1}: {num(x)} + {num(z)} = {num(x+z)}."); x += z
        return f"₹{p:,} is invested at {r}% per annum compound interest, compounded yearly. What is the interest earned in 3 years (in rupees)? " + H["decimal"], num(x - p), "decimal", "\n".join(tr + [f"Interest = {num(x)} - {p} = {num(x-p)}."])
    if k == 5:
        n, m1, x = ri(8, 40), ri(20, 70), ri(1, 9); n2 = n + ri(1, 5); m2 = m1 + ch([-2, -1, 1, 2]); r = m2 * n2 - m1 * n
        if r <= 0: raise Skip
        c = n2 - n; return f"The average of {n} numbers is {m1}. When {c} more number{'s are' if c>1 else ' is'} added, the average becomes {m2}. What is the sum of the added number{'s' if c>1 else ''}? " + H["integer"], str(r), "integer", f"Old sum = {n} x {m1} = {n*m1}.\nNew sum = {n2} x {m2} = {n2*m2}.\nAdded = {n2*m2} - {n*m1} = {r}."
    x, y = sm(range(2, 9), 2); g = math.gcd(x, y); x //= g; y //= g; u = ri(3, 30); w = ri(1, 9) * (x + y); tot = (x + y) * u
    return f"A {tot}-litre mixture has milk and water in the ratio {x}:{y}. If {w} litres of water are added, what percentage of the new mixture is milk? " + H["decimal"], num(Fr(x * u * 100, tot + w)), "decimal", f"One part = {tot} / {x+y} = {u}; milk = {x} x {u} = {x*u}.\nNew total = {tot} + {w} = {tot+w}.\n{x*u} x 100 / {tot+w} = {num(Fr(x*u*100, tot+w))}."
