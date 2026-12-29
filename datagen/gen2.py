"""New puzzle types (not in the kit) with short solver-written traces."""
import itertools, math, collections
from fractions import Fraction as Fr
from gen import R, ch, ri, sm, N, H, DAYS, ands, order, num, L, P, Skip, WORDS
YN = "Answer with just Yes or No."; YNU = "Answer with just one word: True, False or Unknown."

def n_ranking():
    n = ri(4, 7); nm = sm(N, n); o = nm[:]; R.shuffle(o); hi, lo, top, bot = ch([("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"), ("faster", "slower", "fastest", "slowest"), ("heavier", "lighter", "heaviest", "lightest"), ("richer", "poorer", "richest", "poorest")])
    e = {(i, i + 1) for i in range(n - 1)} | {tuple(sorted(sm(range(n), 2))) for _ in range(ri(0, 2))}; st = [(o[i], o[j]) for i, j in e]; R.shuffle(st)
    q = " ".join(f"{a} is {hi} than {b}." if R.random() < .55 else f"{b} is {lo} than {a}." for a, b in st); left = o[:]; tr = ["Write each clue as bigger > smaller: " + ", ".join(f"{a}>{b}" for a, b in st) + "."]
    for x in o[:-1]:
        tr.append(f"{x} is never on the smaller side" + (" among the rest" if x != o[0] else "") + f": next is {x}.")
    tr.append("Order: " + " > ".join(o) + "."); z = R.random(); k = ri(1, n)
    if z < .4: return f"{ands(nm)} are compared. {q} Who is the {order(k)+' ' if k>1 else ''}{top}? {H['name']}", o[k-1], "name", "\n".join(tr + [f"{order(k)} is {o[k-1]}."])
    if z < .7: return f"{q} Among these {n} people, who is the {order(k)+' ' if k>1 else ''}{bot}? {H['name']}", o[-k], "name", "\n".join(tr + [f"{order(k)} from the end is {o[-k]}."])
    x = ch(o); c = o.index(x); return f"{q} How many of these {n} people are {hi} than {x}? {H['integer']}", str(c), "integer", "\n".join(tr + [f"Before {x}: {', '.join(o[:c]) or 'nobody'} = {c}."])

def n_row_rank():
    a, b = sm(N, 2); k = ri(1, 4); l, r = ri(3, 30), ri(3, 30); s = ch([("left", "right", "row"), ("top", "bottom", "class ranking"), ("front", "back", "queue")])
    if k == 1: t = l + r - 1; return f"In a {s[2]}, {a} is {order(l)} from the {s[0]} and {order(r)} from the {s[1]}. How many people are there in total? {H['integer']}", str(t), "integer", f"{a} is counted twice.\nTotal = {l} + {r} - 1 = {t}."
    if k == 2: t = l + r - 1; return f"In a {s[2]} of {t} people, {a} is {order(l)} from the {s[0]}. What is {a}'s position from the {s[1]}? {H['integer']}", str(r), "integer", f"Position from {s[1]} = total - position from {s[0]} + 1.\n{t} - {l} + 1 = {r}."
    if k == 3:
        m = ri(1, 9); t = l + m + r; return f"In a {s[2]}, {a} is {order(l)} from the {s[0]} and {b} is {order(r)} from the {s[1]}. There are {m} people between them, and {a} is nearer the {s[0]} end than {b}. How many people are there in total? {H['integer']}", str(t), "integer", f"Up to {a}: {l}. Between: {m}. From {b} to the {s[1]}: {r}.\n{l} + {m} + {r} = {t}."
    r2 = ri(3, 25); l2 = l + ri(2, 12); t = l2 + r - 1; return f"{a} is {order(l)} from the left and {b} is {order(r)} from the right in a row. When they exchange places, {a} becomes {order(l2)} from the left. How many people are in the row? {H['integer']}", str(t), "integer", f"After the swap {a} stands in {b}'s old place, which is {order(r)} from the right.\nSo that place is {order(l2)} from the left and {order(r)} from the right.\nTotal = {l2} + {r} - 1 = {t}."

NOUN = "cats dogs poets singers doctors painters bakers farmers teachers dancers pilots actors chairs tables pens books apples roses birds robots wizards drummers sailors judges".split()
def _models():   # a model = set of non-empty regions of three sets, existential import on
    for bits in range(1, 128):
        reg = [m + 1 for m in range(7) if bits >> m & 1]
        if all(any(r >> s & 1 for r in reg) for s in range(3)): yield reg
MOD = list(_models())
def _h(m, f, x, y):
    X = [r for r in m if r >> x & 1]; both = [r for r in X if r >> y & 1]
    return {"A": len(both) == len(X), "E": not both, "I": bool(both), "O": len(both) < len(X)}[f]
def n_syllogism():
    a, b, c = sm(NOUN, 3); nm = [a, b, c]; T = {"A": "All {} are {}", "E": "No {} are {}", "I": "Some {} are {}", "O": "Some {} are not {}"}
    f1, f2 = ch("AAEIIO"), ch("AAEIIO"); p1, p2 = ch([(0, 1), (1, 0)]), ch([(1, 2), (2, 1)]); ms = [m for m in MOD if _h(m, f1, *p1) and _h(m, f2, *p2)]
    if not ms: raise Skip
    cs = []
    while len(cs) < 2:
        x = (ch("AEIO"), *ch([(0, 2), (2, 0)]))
        if x not in cs: cs.append(x)
    v = [all(_h(m, *x) for m in ms) for x in cs]; s = lambda f, x, y: T[f].format(nm[x], nm[y])
    if not any(v) and R.random() < .5: raise Skip
    def region(r): return ", ".join((nm[i] if r >> i & 1 else "not " + nm[i]) for i in range(3))
    def why(x, ok):
        if ok:
            d = {("A", "A"): "the chain carries over", ("A", "I"): "the shared ones carry over", ("I", "A"): "the shared ones carry over"}.get((f1, f2), "the premises force it")
            return f"{s(*x)}: every arrangement allowed by the premises has it, {d}. Follows."
        m = min((m for m in ms if not _h(m, *x)), key=len); return f"{s(*x)}: counterexample with only these kinds: [{'] ['.join(region(r) for r in m)}]. Both premises hold, this fails. Does not follow."
    ans = {(1, 1): "both", (1, 0): "first", (0, 1): "second", (0, 0): "neither"}[(int(v[0]), int(v[1]))]; tr = f"Premises: {s(f1,*p1)}; {s(f2,*p2)}.\n(1) {why(cs[0], v[0])}\n(2) {why(cs[1], v[1])}"
    q = f"Statements: {s(f1,*p1)}. {s(f2,*p2)}.\n"; ei = "Assume each group has at least one member. "
    if R.random() < .4: return q + f"Conclusion: {s(*cs[0])}.\n{ei}Does the conclusion necessarily follow? {YN}", "Yes" if v[0] else "No", "word", tr.split("\n(2)")[0].replace("(1) ", "")
    return q + f"Conclusions: (1) {s(*cs[0])}. (2) {s(*cs[1])}.\n{ei}Which conclusions necessarily follow? Answer with just one word: first, second, both or neither.", ans, "word", tr

def n_knights():
    n = ri(2, 4); nm = sm(N, n); A, B = ch([("knight", "knave"), ("truth-teller", "liar"), ("saint", "sinner")]); st = []; w = [R.random() < .5 for _ in nm]
    def make(i):
        for _ in range(60):
            j, k = ch(range(n)), ch(range(n)); z = ri(1, 5)
            if z == 1 and j != i: f, t = (lambda v, j=j: not v[j]), f"{nm[j]} is a {B}."
            elif z == 2 and j != i: f, t = (lambda v, j=j: v[j]), f"{nm[j]} is a {A}."
            elif z == 3 and j != i: f, t = (lambda v, j=j: v[i] == v[j]), f"{nm[j]} and I are of the same kind."
            elif z == 4: f, t = (lambda v, c=ri(0, n): sum(v) == c), None; c = f.__defaults__[0]; t = f"Exactly {c} of us {'is a '+A if c==1 else 'are '+A+'s'}."
            elif z == 5 and j != k and i not in (j, k): f, t = (lambda v, j=j, k=k: v[j] != v[k]), f"{nm[j]} and {nm[k]} are of different kinds."
            else: continue
            if f(w) == w[i]: return f, t
        raise Skip
    S = [make(i) for i in range(n)]; sol = [v for v in itertools.product([True, False], repeat=n) if all(S[i][0](v) == v[i] for i in range(n))]
    if len(sol) != 1: raise Skip
    tr = []; fin = None
    for v in itertools.product([True, False], repeat=n):
        lab = " ".join(f"{x}={'T' if t else 'F'}" for x, t in zip(nm, v)); b = next((i for i in range(n) if S[i][0](v) != v[i]), None)
        if b is None: tr.append(f"{lab}: every statement fits. This is it."); fin = v; break
        tr.append(f"{lab}: {nm[b]}'s statement is {'true' if S[b][0](v) else 'false'} but {nm[b]} is {'T' if v[b] else 'F'}. No.")
    q = f"On an island every person is either a {A}, who always tells the truth, or a {B}, who always lies. " + " ".join(f'{x} says: "{s[1]}"' for x, s in zip(nm, S)); x = ch(range(n)); head = f"T = {A}, F = {B}. Try the cases.\n" + "\n".join(tr)
    if R.random() < .5: return q + f" How many {A}s are there? {H['integer']}", str(sum(fin)), "integer", head + f"\nNumber of T = {sum(fin)}.", str(sum(sol[0]))
    return q + f" What is {nm[x]}? Answer with just one word: {A} or {B}.", A if fin[x] else B, "word", head + f"\n{nm[x]} is {'T' if fin[x] else 'F'}: {A if fin[x] else B}.", A if sol[0][x] else B

def n_one_truth():
    n = ri(3, 5); nm = sm(N, n); g = ch(nm); true1 = R.random() < .6; S = []; 
    for x in nm:
        y = ch([z for z in nm if z != x]); S.append(ch([(lambda c, x=x: c == x, "I did it."), (lambda c, x=x: c != x, "I did not do it."), (lambda c, y=y: c == y, f"{y} did it."), (lambda c, y=y: c != y, f"{y} did not do it.")]))
    want = 1 if true1 else n - 1; C = [c for c in nm if sum(s[0](c) for s in S) == want]
    if C != [g]: raise Skip
    tr = [f"Need exactly {want} true."]
    for c in nm:
        t = [s[0](c) for s in S]; tr.append(f"If {c}: {' '.join('T' if v else 'F' for v in t)} = {sum(t)} true" + (". Fits." if sum(t) == want else "."))
    return f"One of {ands(nm)} {ch(['broke a window','took the last sweet','hid the trophy','ate the cake'])}. " + " ".join(f'{x} says: "{s[1]}"' for x, s in zip(nm, S)) + f" Exactly one of these statements is {'true' if true1 else 'false'}. Who did it? {H['name']}", g, "name", "\n".join(tr + [f"So it was {g}."])

def n_venn():
    a, b = sm(["tea", "coffee", "milk", "juice", "cricket", "football", "chess", "music", "dance", "art"], 2); x, y, z, o = ri(3, 40), ri(3, 40), ri(2, 25), ri(0, 20); t = x + y + z + o; g = ch(["students", "people", "members"]); k = ri(1, 4); A, B = x + z, y + z
    if k == 1: return f"In a group of {t} {g}, {A} like {a}, {B} like {b} and {z} like both. How many like neither? {H['integer']}", str(o), "integer", f"At least one = {A} + {B} - {z} = {A+B-z}.\nNeither = {t} - {A+B-z} = {o}."
    if k == 2: return f"Out of {t} {g}, {A} like {a}, {B} like {b} and {o} like neither. How many like both? {H['integer']}", str(z), "integer", f"At least one = {t} - {o} = {t-o}.\nBoth = {A} + {B} - {t-o} = {z}."
    if k == 3: return f"In a group, {A} {g} like {a}, {B} like {b} and {z} like both. How many like exactly one of the two? {H['integer']}", str(x + y), "integer", f"Only {a} = {A} - {z} = {x}.\nOnly {b} = {B} - {z} = {y}.\n{x} + {y} = {x+y}."
    c = "tennis"; r = [ri(1, 15) for _ in range(8)]; oa, ob, oc, ab, ac, bc, abc, no = r; T = sum(r); A, B, C_ = oa+ab+ac+abc, ob+ab+bc+abc, oc+ac+bc+abc
    s2 = ab+ac+bc+3*abc; return f"In a survey of {T} {g}, {A} like {a}, {B} like {b}, {C_} like {c}, {ab+abc} like {a} and {b}, {ac+abc} like {a} and {c}, {bc+abc} like {b} and {c}, and {abc} like all three. How many like none of them? {H['integer']}", str(no), "integer", f"Singles: {A} + {B} + {C_} = {A+B+C_}.\nPairs: {ab+abc} + {ac+abc} + {bc+abc} = {s2}.\nAt least one = {A+B+C_} - {s2} + {abc} = {T-no}.\nNone = {T} - {T-no} = {no}."

def n_ages():
    a, b = sm(N, 2); y = ri(4, 30); k = ri(2, 5); t = ri(2, 15); x = k * (y + t) - t
    if x > 95: raise Skip
    if R.random() < .5: d = x - y; return f"{a} is {d} years older than {b}. In {t} years {a} will be {k} times as old as {b} will be then. How old is {b} now? {H['integer']}", str(y), "integer", f"The difference stays {d}.\nThen {b}'s age x satisfies {k}x - x = {d}, so {k-1}x = {d}, x = {y+t}.\nNow {b} is {y+t} - {t} = {y}."
    s = x + y; return f"The ages of {a} and {b} add up to {s}. In {t} years {a} will be {k} times as old as {b}. How old is {a} now? {H['integer']}", str(x), "integer", f"In {t} years the sum is {s} + 2 x {t} = {s+2*t}.\nThat is {k} + 1 = {k+1} parts: one part = {s+2*t} / {k+1} = {y+t}.\n{a} then = {k} x {y+t} = {x+t}, now {x+t} - {t} = {x}."

def n_symbols():
    ops = "+-x/"; sg = sm(["@", "#", "$", "&", "%", "*"], 4) if R.random() < .5 else list("+-x/"); mp = dict(zip(sg, sm(list(ops), 4)))
    if all(k == v for k, v in mp.items()): raise Skip
    a, b, c, d = ri(2, 12), ri(2, 9), ri(2, 9), ri(1, 15); s = [ch(sg) for _ in range(3)]; e = [a, mp[s[0]], b, mp[s[1]], c, mp[s[2]], d]; tr = ["Real expression: " + " ".join(map(str, e)) + "."]; t = e[:]
    for grp in ("x/", "+-"):
        i = 1
        while i < len(t):
            if t[i] in grp:
                u, o, v = t[i-1:i+2]; r = Fr(u) * v if o == "x" else Fr(u) / v if o == "/" else Fr(u) + v if o == "+" else Fr(u) - v
                if r.denominator != 1: raise Skip
                t[i-1:i+2] = [int(r)]; tr.append(f"{u} {o} {v} = {r}" + (f": {' '.join(map(str, t))}." if len(t) > 1 else "."))
            else: i += 2
    nm = {"+": "addition", "-": "subtraction", "x": "multiplication", "/": "division"}; return "If " + ", ".join(f"'{k}' means {nm[v]}" for k, v in mp.items()) + f", what is the value of {a} {s[0]} {b} {s[1]} {c} {s[2]} {d}? Use the usual order of operations. {H['integer']}", str(t[0]), "integer", "\n".join(tr)

def n_inequality():
    n = ri(4, 6); v = sm("ABCDEFGHKMPQRSTW", n); o = [ch([">", ">", ">="]) for _ in range(n - 1)]; i, j = sorted(sm(range(n), 2)); fwd = R.random() < .6; parts = [f"{v[k]} {o[k]} {v[k+1]}" if R.random() < .6 else f"{v[k+1]} {'<' if o[k]=='>' else '<='} {v[k]}" for k in range(n - 1)]; R.shuffle(parts)
    rel = ">" if ">" in o[i:j] else ">="; ask = ch([">", ">=", "<"]); x, y = (v[i], v[j]) if fwd else (v[j], v[i]); tr = "Chain: " + " ".join(c for k in range(n) for c in ([v[k]] + ([o[k]] if k < n - 1 else []))) + f".\nSo {v[i]} {rel} {v[j]}" + (", equality is possible" if rel == ">=" else "") + ".\n"
    if fwd: a = {">": "True" if rel == ">" else "Unknown", ">=": "True", "<": "False"}[ask]
    else: a = {">": "False", ">=": "False" if rel == ">" else "Unknown", "<": "True" if rel == ">" else "Unknown"}[ask]
    return f"Given: {', '.join(parts)}. Is the statement {x} {ask} {y} true, false, or unknown from the given facts? {YNU}", a, "word", tr + f"{x} {ask} {y}: {a}."

def n_dice():
    if R.random() < .5:
        k = ri(1, 6); f = ch([1, 2, 3]); a, b = sm([1, 2, 3], 2); return f"A standard die (opposite faces add up to 7) shows {k} on top. What number is on the bottom? {H['integer']}", str(7 - k), "integer", f"Opposite faces add up to 7: 7 - {k} = {7-k}."
    n = ri(3, 8); k = ri(0, 3); v = [8, 12 * (n - 2), 6 * (n - 2) ** 2, (n - 2) ** 3][3 - k]; ex = {3: f"Corner cubes: 8.", 2: f"Edge cubes, not corners: 12 x ({n} - 2) = {12*(n-2)}.", 1: f"Face centres: 6 x ({n} - 2)^2 = 6 x {(n-2)**2} = {6*(n-2)**2}.", 0: f"Inner cube: ({n} - 2)^3 = {(n-2)**3}."}[k]
    return f"A large cube painted on all faces is cut into {n**3} equal small cubes ({n} along each edge). How many small cubes have exactly {k} painted face{'s' if k!=1 else ''}? {H['integer']}", str(v), "integer", ex

def n_cube_net():
    c = sm(["red", "blue", "green", "yellow", "white", "black"], 6); op = {c[0]: c[1], c[1]: c[0], c[2]: c[3], c[3]: c[2], c[4]: c[5], c[5]: c[4]}; x = ch(c[:2]); adj = c[2:]; R.shuffle(adj)
    return f"The six faces of a cube are painted red, blue, green, yellow, white and black, one colour each. The {x} face touches the {ands(adj)} faces. Which colour is opposite {x}? {H['word']}", op[x], "word", f"{x} touches {', '.join(adj)}.\nThe only colour left is {op[x]}, so it is opposite."

def n_grid_paths():
    r, c = ri(2, 5), ri(2, 5); bl = {(ri(0, r - 1), ri(0, c - 1)) for _ in range(ri(0, 3))} - {(0, 0), (r - 1, c - 1)}; g = [[0] * c for _ in range(r)]; tr = ["Paths to each cell = from above + from left, blocked = 0."]
    for i in range(r):
        for j in range(c): g[i][j] = 0 if (i, j) in bl else 1 if i == j == 0 else (g[i-1][j] if i else 0) + (g[i][j-1] if j else 0)
        tr.append(f"Row {i+1}: {' '.join(map(str, g[i]))}")
    return f"A robot moves on a grid with {r} rows and {c} columns from the top-left cell to the bottom-right cell, going only right or down. " + (f"Blocked cells: {', '.join(f'(row {i+1}, column {j+1})' for i, j in sorted(bl))}. " if bl else "") + f"How many different paths are there? {H['integer']}", str(g[-1][-1]), "integer", "\n".join(tr)

def n_swaps():
    n = ri(3, 5); nm = sm(N, n); it = sm(["a red ball", "a blue ball", "a green ball", "a kite", "a puzzle", "a book", "a drum"], n); s = [x.split(" ", 1)[1] for x in it]; at = dict(zip(nm, s)); q = "At the start, " + ands(f"{a} has {b}" for a, b in zip(nm, it)) + "."; tr = ["Start: " + ", ".join(f"{a}:{b}" for a, b in at.items()) + "."]
    for i in range(ri(3, 7)): a, b = sm(nm, 2); at[a], at[b] = at[b], at[a]; q += f" {['Then','Next','After that'][i%3]} {a} and {b} swap."; tr.append(f"{a}<->{b}: {a}:{at[a]}, {b}:{at[b]}.")
    x = ch(nm); return q + f" Who has the {at[x]} at the end? {H['name']}", x, "name", "\n".join(tr + [f"End: {', '.join(f'{a}:{b}' for a, b in at.items())}."])

def n_word_test():
    k = ri(1, 4); w = ch(WORDS)
    if k == 1: i, d = ri(5, 20), ri(1, 5); s = ch([1, -1]); return f"In the English alphabet, which letter is {order(d)} to the {'right' if s>0 else 'left'} of the {order(i)} letter from the left? {H['sequence']}", L(i + s * d), "sequence", f"Position {i} {'+' if s>0 else '-'} {d} = {i+s*d}, which is {L(i+s*d)}."
    if k == 2: s = "".join(sorted(w)); i = ri(1, len(w)); return f"The letters of {w} are arranged in alphabetical order. Which letter is {order(i)} from the left? {H['sequence']}", s[i-1], "sequence", f"Sorted: {' '.join(s)}.\n{order(i)}: {s[i-1]}."
    if k == 3: s = "".join(sorted(w)); c = [a for a, b in zip(w, s) if a == b]; return f"If the letters of {w} are arranged in alphabetical order from left to right, how many letters stay in the same position? {H['integer']}", str(len(c)), "integer", f"Word:   {' '.join(w)}\nSorted: {' '.join(s)}\nSame place: {', '.join(c) or 'none'} = {len(c)}."
    ws = sm(WORDS, 5); s = sorted(ws); i = ri(1, 5); return f"Arrange these words in dictionary order: {', '.join(ws)}. Which word comes {order(i)}? {H['word']}", s[i-1], "word", f"Order: {', '.join(s)}.\n{order(i)}: {s[i-1]}."

def n_analogy():
    if R.random() < .5:
        k = ri(1, 4); f, t, w = {1: (lambda x: x * x + 1, "n^2 + 1", lambda x: f"{x} x {x} + 1 = {x*x} + 1 = {x*x+1}"), 2: (lambda x: x * x - x, "n^2 - n", lambda x: f"{x} x {x} - {x} = {x*x} - {x} = {x*x-x}"), 3: (lambda x: x ** 3, "n^3", lambda x: f"{x} x {x} x {x} = {x*x} x {x} = {x**3}"), 4: (lambda x: 3 * x + 2, "3n + 2", lambda x: f"3 x {x} + 2 = {3*x} + 2 = {3*x+2}")}[k]; a, b, c = sm(range(3, 13), 3); return f"{a} : {f(a)} :: {b} : {f(b)} :: {c} : ? Which number replaces the question mark, using the same simple rule? {H['integer']}", str(f(c)), "integer", f"Rule {t}: {w(a)}; {w(b)}.\n{w(c)}."
    d = [ri(1, 6) for _ in range(3)]; w, v = ("".join(L(ri(1, 26)) for _ in range(3)) for _ in range(2)); f = lambda s: "".join(L(P(c) + x) for c, x in zip(s, d)); return f"{w} is to {f(w)} as {v} is to what? {H['sequence']}", f(v), "sequence", f"Compare {w} with {f(w)}: {', '.join(f'{a}->{b} (+{x})' for a, x, b in zip(w, d, f(w)))}.\n{v}: {', '.join(f'{a}+{x}={b}' for a, x, b in zip(v, d, f(v)))}."

def n_odd_one():
    k = ri(1, 4); fac = lambda x: next((i for i in range(2, x) if x % i == 0), x); pr = [p for p in range(11, 98) if fac(p) == p]
    if k == 1: o = ch([x for x in range(21, 98, 2) if x not in pr]); g = sm(pr, 4); t = "primes"; w = lambda x: f"{x}: no divisor among 2, 3, 5, 7, prime." if fac(x) == x else f"{x} = {fac(x)} x {x//fac(x)}, not prime."
    elif k == 2: g = [i * i for i in sm(range(4, 16), 4)]; o = ch([x for x in range(20, 200) if math.isqrt(x) ** 2 != x]); t = "squares"; w = lambda x: f"{x} = {math.isqrt(x)}^2, square." if math.isqrt(x) ** 2 == x else f"{x}: {math.isqrt(x)}^2 = {math.isqrt(x)**2}, {math.isqrt(x)+1}^2 = {(math.isqrt(x)+1)**2}, not a square."
    elif k == 3: m = ch([7, 9, 11, 13]); g = [m * i for i in sm(range(3, 15), 4)]; o = m * ri(4, 14) + ri(1, m - 1); t = f"multiples of {m}"; w = lambda x: f"{x} = {m} x {x//m}" + (f" + {x%m}, not a multiple." if x % m else ", multiple.")
    else:
        s = ri(6, 12); c = [x for x in range(20, 99) if x // 10 + x % 10 == s]
        if len(c) < 4: raise Skip
        g = sm(c, 4); o = ch([x for x in range(20, 99) if x // 10 + x % 10 != s and x % 10]); t = "digit sums"; w = lambda x: f"{x}: {x//10} + {x%10} = {x//10+x%10}."
    al = g + [o]; R.shuffle(al); hint = f" (think of {t})" if k != 3 else " (think of multiples)"
    return f"Four of these numbers share a property and one does not: {', '.join(map(str, al))}. Which is the odd one out{hint}? {H['integer']}", str(o), "integer", "\n".join(w(x) for x in al) + f"\nOdd one: {o}."

def n_matrix():
    k = ri(1, 3); f = {1: lambda a, b: a + b, 2: lambda a, b: a * b, 3: lambda a, b: a * b + a}[k]; rw = [(ri(2, 12), ri(2, 9)) for _ in range(3)]; T = [f(*r) for r in rw]; d = {1: "+", 2: "x"}
    ex = lambda a, b: f"{a} {d[k]} {b} = {f(a,b)}" if k < 3 else f"{a} x {b} + {a} = {f(a,b)}"
    return "In each row of this table the third number is obtained from the first two by the same rule:\n" + "\n".join(f"{a}  {b}  {t if i<2 else '?'}" for i, ((a, b), t) in enumerate(zip(rw, T))) + f"\nWhich number replaces the question mark? {H['integer']}", str(T[2]), "integer", f"Row 1: {ex(*rw[0])}.\nRow 2: {ex(*rw[1])}.\nRow 3: {ex(*rw[2])}."

def n_count():
    k = ri(1, 6)
    if k == 1: n = ri(5, 30); return f"At a party of {n} people everyone shakes hands once with everyone else. How many handshakes are there? {H['integer']}", str(n*(n-1)//2), "integer", f"{n} x {n-1} / 2 = {n*(n-1)} / 2 = {n*(n-1)//2}."
    if k == 2: n = ri(6, 64); return f"{n} players enter a knockout tournament; each match eliminates one player. How many matches are needed to find the winner? {H['integer']}", str(n - 1), "integer", f"One winner, so {n} - 1 = {n-1} eliminations, one per match."
    if k == 3: h, l = ri(3, 30), ri(3, 30); return f"A farm has only hens and cows, with {h+l} heads and {2*h+4*l} legs in total. How many cows are there? {H['integer']}", str(l), "integer", f"If all were hens: 2 x {h+l} = {2*(h+l)} legs.\nExtra legs: {2*h+4*l} - {2*(h+l)} = {2*l}; each cow adds 2.\nCows = {2*l} / 2 = {l}."
    if k == 4: n = ri(5, 40); g = ri(2, 12); return f"Poles stand in a straight line {g} m apart, one at each end. If there are {n} poles, how long is the line in metres? {H['integer']}", str((n-1)*g), "integer", f"Gaps = {n} - 1 = {n-1}.\n{n-1} x {g} = {(n-1)*g}."
    if k == 5:
        w = ch(["BANANA", "LEVEL", "APPLE", "MISSED", "PEPPER", "TITAN", "CHAIR", "TIGER", "BALLOON"]); c = collections.Counter(w); d = math.prod(math.factorial(v) for v in c.values()); rp = [f"{a} {v} times" for a, v in c.items() if v > 1]
        return f"In how many different ways can all the letters of {w} be arranged? {H['integer']}", str(math.factorial(len(w)) // d), "integer", f"{len(w)} letters: {len(w)}! = {math.factorial(len(w))}.\nRepeats: {', '.join(rp) or 'none'}; divide by {d}.\n{math.factorial(len(w))} / {d} = {math.factorial(len(w))//d}."
    d, u, j = ri(8, 40), ri(3, 7), ri(1, 2); h = d; day = 0; tr = [f"Net gain per day: {u} - {j} = {u-j} m."]; m = -(-(d - u) // (u - j)); m = max(m, 0)
    return f"A snail at the bottom of a {d} m well climbs {u} m each day and slips back {j} m each night. On which day does it reach the top? {H['integer']}", str(m + 1), "integer", "\n".join(tr + [f"The last climb covers {u} m, so it must first be at {d} - {u} = {d-u} m.", f"{d-u} / {u-j} rounded up = {m} days, then 1 more.", f"Day {m+1}."])

def n_machine():
    k = ri(1, 3); n = ri(5, 6); a = sm(range(11, 99), n)
    if k < 3:
        b = a[:]; st = []; tgt = sorted(a, reverse=k == 2)
        for i in range(n):
            if b[i] != tgt[i]: j = b.index(tgt[i]); b.insert(i, b.pop(j)); st.append(b[:])
        if len(st) < 3: raise Skip
        s = ri(2, len(st)); p = ri(1, n); return f"A machine rearranges a line of numbers. In each step it moves the {'smallest' if k==1 else 'largest'} number not yet in place to the front of the unplaced part; numbers already in place cost no step. Input: {' '.join(map(str, a))}. Which number is {order(p)} from the left after step {s}? {H['integer']}", str(st[s-1][p-1]), "integer", "\n".join(f"Step {i+1}: {' '.join(map(str, x))}" for i, x in enumerate(st[:s])) + f"\n{order(p)} number: {st[s-1][p-1]}."
    x = ri(3, 30); q = []; tr = []
    for _ in range(ri(4, 6)):
        z = ri(1, 4); m = ri(2, 9)
        if z == 1: y = x + m; q.append(f"add {m}"); tr.append(f"{x} + {m} = {y}.")
        elif z == 2: y = x - m; q.append(f"subtract {m}"); tr.append(f"{x} - {m} = {y}.")
        elif z == 3 and abs(x) < 200: y = x * m; q.append(f"multiply by {m}"); tr.append(f"{x} x {m} = {y}.")
        else: y = x // 2 if x % 2 == 0 else x + 1; q.append("halve it if it is even, otherwise add 1"); tr.append(f"{x} is {'even: half is' if x%2==0 else 'odd: + 1 ='} {y}.")
        x0 = x; x = y
    s = tr[0].split()[0]; return f"Start with {s}. Then do these steps in order: {'; '.join(q)}. What is the result? {H['integer']}", str(x), "integer", "\n".join(tr)

def n_schedule_len():
    n = ri(4, 7); v = "ABCDEFG"[:n]; d = {x: ri(1, 9) for x in v}; pre = {x: sorted(sm(v[:i], min(i, ch([0, 1, 1, 2])))) for i, x in enumerate(v)}; e = {}; tr = []
    for x in v: m = max([e[p] for p in pre[x]] or [0]); e[x] = m + d[x]; tr.append(f"{x}: " + (f"starts after {', '.join(f'{p} ({e[p]})' for p in pre[x])}, " if pre[x] else "") + f"{m} + {d[x]} = {e[x]}.")
    o = list(v); R.shuffle(o) if R.random() < .3 else None; return "A project has these tasks. " + " ".join(f"Task {x} takes {d[x]} days" + (f" and can start only after {ands(pre[x])} {'are' if len(pre[x])>1 else 'is'} finished." if pre[x] else ".") for x in o) + f" Tasks can run at the same time. What is the least number of days to finish everything? {H['integer']}", str(max(e.values())), "integer", "\n".join(tr + [f"Largest finish: {max(e.values())}."])

def n_route():
    n = ri(4, 6); t = sm("Alton Barton Corby Dalton Elmsley Farley Garston Hilton".split(), n); E = {}
    for i in range(1, n): E[t[ch(range(i))], t[i]] = ri(2, 20)
    for _ in range(ri(2, 4)): a, b = sm(range(n), 2); E.setdefault((t[min(a, b)], t[max(a, b)]), ri(2, 25))
    A = collections.defaultdict(dict); [(A[a].__setitem__(b, w), A[b].__setitem__(a, w)) for (a, b), w in E.items()]; s, g = t[0], t[-1]; D = {s: 0}; done = []; tr = [f"Start {s} = 0."]
    while g not in done:
        u = min((x for x in D if x not in done), key=D.get); done.append(u)
        if u == g: break
        up = []
        for v, w in A[u].items():
            if v not in done and D[u] + w < D.get(v, 999): D[v] = D[u] + w; up.append(f"{v} {D[u]}+{w}={D[v]}")
        tr.append(f"Fix {u} ({D[u]}): {', '.join(up) or 'no better route'}.")
    e = list(E.items()); R.shuffle(e); return "Two-way roads: " + ", ".join(f"{a}-{b} {w} km" for (a, b), w in e) + f". What is the length in km of the shortest route from {s} to {g}? {H['integer']}", str(D[g]), "integer", "\n".join(tr + [f"Fix {g} ({D[g]})."])

def n_chain():
    n = ri(4, 7); v = sm("ABCDEFGHJKLMNPQRSTUVWXYZ", n); val = {v[0]: ri(1, 12)}; dfn = {v[0]: str(val[v[0]])}; tr = [f"{v[0]} = {val[v[0]]}."]
    for i in range(1, n):
        a = v[i-1]; b = ch(v[:i]); z = ri(1, 3); m = ri(2, 9)
        if z == 1: val[v[i]] = val[a] + val[b]; dfn[v[i]] = f"{a} + {b}"; tr.append(f"{v[i]} = {val[a]} + {val[b]} = {val[v[i]]}.")
        elif z == 2: val[v[i]] = val[a] - m; dfn[v[i]] = f"{a} - {m}"; tr.append(f"{v[i]} = {val[a]} - {m} = {val[v[i]]}.")
        else: val[v[i]] = val[a] * 2; dfn[v[i]] = f"2 x {a}"; tr.append(f"{v[i]} = 2 x {val[a]} = {val[v[i]]}.")
    o = v[:]; R.shuffle(o); return f"Given {', '.join(f'{x} = {dfn[x]}' for x in o)}. What is the value of {v[-1]}? {H['integer']}", str(val[v[-1]]), "integer", "\n".join(tr)

def n_boxes():
    n = ri(4, 6); nm = sm(["red", "blue", "green", "yellow", "white", "black", "pink", "grey"], n); o = nm[:]; R.shuffle(o); p = {x: i + 1 for i, x in enumerate(o)}; W = ["", "one", "two", "three"]; cl = []; tr = []; a = ch(o); cl.append(f"The {a} box is {order(p[a])} from the bottom."); at = {a: p[a]}; tr.append(f"{a} = {p[a]}.")
    for x in sm([y for y in o if y != a], n - 2):
        y = ch(list(at)); d = p[x] - p[y]; cl.append(f"The {x} box is immediately {'above' if d>0 else 'below'} the {y} box." if abs(d) == 1 else f"The {x} box is {'above' if d>0 else 'below'} the {y} box with exactly {W[abs(d)-1] if abs(d)<5 else abs(d)-1} box{'es' if abs(d)>2 else ''} between them."); at[x] = p[x]; tr.append(f"{x}: {p[y]} {'+' if d>0 else '-'} {abs(d)} = {p[x]}.")
    l = next(x for x in o if x not in at); tr.append(f"Left over: {l} = {p[l]}."); R.shuffle(cl); k = ri(1, n)
    return f"{n} boxes ({', '.join(nm)}) are stacked one on another. " + " ".join(cl) + f" Which box is {order(k)} from the top? {H['word']}", o[-k], "word", "\n".join(tr + [f"Bottom to top: {' '.join(o)}.", f"{order(k)} from the top is {n+1-k} from the bottom: {o[-k]}."])

def n_logic():
    A = ["it rains", "the match is cancelled", "Ravi goes home", "the shop is open", "the alarm rings", "Meera studies", "the light is on", "the train is late"]; n = ri(2, 4); p = sm(A, n + 1); neg = lambda s: "not (" + s + ")"; q = " ".join(f"If {a}, then {b}." for a, b in sorted(zip(p, p[1:]), key=lambda _: R.random())); k = ri(1, 4); i = n
    ch_ = "; ".join(f"{a} -> {b}" for a, b in zip(p, p[1:])); 
    f, g, a, w = {1: (p[0], p[-1], "True", "The first holds, so each next one holds."), 2: ("It is not true that " + p[-1], p[0], "False", "The last one fails, so going back each earlier one must fail."), 3: (p[-1], p[0], "Unknown", "The last holding does not force the earlier ones; they could be false."), 4: ("It is not true that " + p[0], p[-1], "Unknown", "The first failing says nothing about the later ones.")}[k]
    return f"{q} Fact: {f[0].upper()+f[1:]}. Is the statement \"{g}\" true, false or unknown? {YNU}", a, "word", f"Chain: {ch_}.\nFact: {f}.\n{w}\n{a}."

def n_clock():
    k = ri(1, 3); h, m = ri(1, 12), 5 * ri(0, 11)
    if k == 1: t = h % 12 * 60 + m; r = (720 - t) % 720; rh = r // 60 or 12; return f"A wall clock seen in a mirror appears to show {h}:{m:02d}. What is the actual time? Answer in H:MM 12-hour form.", f"{rh}:{r%60:02d}", "time", f"Actual = 12:00 - shown time.\n12:00 - {h}:{m:02d} = {rh}:{r%60:02d}."
    if k == 2: g = ri(2, 6); s = ri(2, 11); s = s if s != g else s + 1; T = Fr((g - 1) * 0 + 1); x = ri(2, 9); return f"A clock takes {(g-1)*x} seconds to strike {g}. How many seconds does it take to strike {s}? {H['integer']}", str((s-1)*x), "integer", f"{g} strikes have {g-1} gaps: each {(g-1)*x} / {g-1} = {x} s.\n{s} strikes have {s-1} gaps: {s-1} x {x} = {(s-1)*x}."
    l = ri(2, 12); hr = ri(4, 30); return f"A clock gains {l} minutes every hour. It is set right at noon. How many minutes ahead is it after {hr} hours of true time? {H['integer']}", str(l * hr), "integer", f"{l} x {hr} = {l*hr}."
