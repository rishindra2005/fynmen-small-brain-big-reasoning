"""build_novel.py: data/novel.jsonl = 12 puzzle types that appear in no training file (written after the submitted model was trained). Answers come from direct simulation or counting."""
import random, json, itertools
R = random.Random(20261229); N = "Asha Ravi Meera Kabir Tara Omkar Leela Dev Nisha Farah Imran Grace Sunil Wei Hana Lucas".split(); AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
o = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1:'st',2:'nd',3:'rd'}.get(n % 10,'th')}"
def letter_pos():
    a, b = R.randint(5, 14), R.randint(2, 9); s = R.random() < .5; i = (a - 1) if s else 26 - a; r = R.random() < .5; j = i + b if r else i - b
    if not 0 <= j < 26: return letter_pos()
    return f"In the English alphabet written from A to Z, which letter is the {o(b)} to the {'right' if r else 'left'} of the {o(a)} letter from the {'left' if s else 'right'} end? Answer with just the letter.", AZ[j]
def lift():
    f = R.randint(3, 12); q = f"A lift starts on floor {f}."; 
    for _ in range(R.randint(4, 6)):
        d = R.choice([x for x in range(-6, 8) if x and 0 <= f + x <= 25]); f += d; q += f" It goes {'up' if d > 0 else 'down'} {abs(d)} floor{'s' if abs(d) > 1 else ''}."
    return q + " On which floor is it now? Answer with just the number.", f
def handshakes():
    c, s = R.randint(2, 9), R.randint(0, 9); P = [(i, k) for i in range(c) for k in (0, 1)] + [(100 + i, 0) for i in range(s)]
    return f"At a party there are {c} married couples" + (f" and {s} single {'people' if s > 1 else 'person'}" if s else "") + ". Everyone shakes hands exactly once with every other person except their own spouse. How many handshakes take place? Answer with just the number.", sum(a[0] != b[0] for a, b in itertools.combinations(P, 2))
def queue():
    n = R.sample(N, 9); L = n[:4]; q = f"A queue at a ticket counter is, from front to back: {', '.join(L)}."; k = 4
    for _ in range(R.randint(4, 6)):
        c = R.choice("jsl") if len(L) > 2 else "j"
        if c == "j" and k < 9: q += f" {n[k]} joins at the back."; L.append(n[k]); k += 1
        elif c == "s": q += " The person at the front is served and leaves."; L.pop(0)
        else: x = R.choice(L); q += f" {x} gives up and leaves the queue."; L.remove(x)
    p = R.randrange(len(L)); return q + f" Who is now {o(p+1)} from the front? Answer with just the name.", L[p]
def bulbs():
    n = R.randint(10, 24); K = sorted(R.sample(range(2, 7), R.randint(2, 3))); on = sum(sum(i % k == 0 for k in K) % 2 for i in range(1, n + 1))
    return f"{n} bulbs numbered 1 to {n} are all off. " + " ".join(f"{w} person flips the switch of every bulb whose number is a multiple of {k}." for w, k in zip(("The first", "The second", "The third"), K)) + " How many bulbs are on at the end? Answer with just the number.", on
def painted():
    a, b, c = (R.randint(3, 6) for _ in range(3)); f = R.randint(0, 3)
    t = sum((x in (0, a-1)) + (y in (0, b-1)) + (z in (0, c-1)) == f for x in range(a) for y in range(b) for z in range(c))
    return f"A wooden block measuring {a} cm by {b} cm by {c} cm is painted on all its outer faces and then cut into 1 cm cubes. How many of the small cubes have {'no' if f == 0 else 'exactly ' + str(f)} painted face{'s' if f != 1 else ''}? Answer with just the number.", t
def coins():
    C = R.choice([(1, 2, 5), (2, 5, 10), (1, 5, 10)]); t = R.randint(9, 24) if C[0] < 2 else R.randint(14, 34); w = [1] + [0] * t
    for x in C:
        for i in range(x, t + 1): w[i] += w[i-x]
    return (f"In how many different ways can you pay exactly {t} rupees using only {C[0]}-rupee, {C[1]}-rupee and {C[2]}-rupee coins? You have plenty of each, need not use every kind, and order does not matter. Answer with just the number.", w[t]) if w[t] else coins()
def think():
    x = n = R.randint(3, 20); q = "I think of a number."
    for _ in range(R.randint(3, 4)):
        c = R.choice("+-*/") 
        if c == "/" and not any(n % d == 0 for d in (2, 3, 4)): c = "+"
        if c == "*" and n > 60: c = "-"
        k = R.randint(2, 12) if c in "+-" else R.randint(2, 4) if c == "*" else R.choice([d for d in (2, 3, 4) if n % d == 0])
        if c == "-" and n <= k: c = "+"
        n = {"+": n + k, "-": n - k, "*": n * k, "/": n // k}[c]; q += {"+": f" I add {k}.", "-": f" I subtract {k}.", "*": f" I multiply the result by {k}.", "/": f" I divide the result by {k}."}[c]
    return q + f" I end up with {n}. What number did I think of? Answer with just the number.", x
def circle_out():
    n, k = R.randint(5, 8), R.randint(2, 4); P = R.sample(N, n); L = P[:]; i = 0
    while len(L) > 1: i = (i + k - 1) % len(L); L.pop(i)
    return f"{', '.join(P[:-1])} and {P[-1]} stand in a circle in that order. Counting starts with {P[0]} as 1 and goes round in the same order. Every person who is counted as {k} leaves the circle, and counting restarts from 1 with the next person still standing. This continues until one person is left. Who is it? Answer with just the name.", L[0]
def socks():
    c = R.sample("red blue black white green grey".split(), R.randint(3, 4)); v = [R.randint(2, 11) for _ in c]; m = R.randint(0, 1); d = f"{', '.join(f'{a} {b}' for a, b in zip(v[:-1], c))} and {v[-1]} {c[-1]}"
    if m: k = R.randint(3, 4); g = sum(min(x, k - 1) for x in v) + 1; return (f"A bag holds {d} balls. You take balls out without looking. What is the smallest number you must take to be certain of having at least {k} of the same colour? Answer with just the number.", g) if max(v) >= k else socks()
    j = R.randrange(len(c)); return f"A bag holds {d} balls. You take balls out without looking. What is the smallest number you must take to be certain of having at least one {c[j]} ball? Answer with just the number.", sum(v) - v[j] + 1
def skyline():
    h = R.sample(range(2, 40), R.randint(6, 9)); s = R.random() < .5; L = h if s else h[::-1]; t = m = 0
    for x in L:
        if x > m: t += 1; m = x
    return f"Buildings stand in a row. Their heights in metres from left to right are {', '.join(map(str, h))}. A building is visible from one end if every building between it and that end is shorter. How many buildings are visible to someone looking from the {'left' if s else 'right'} end? Answer with just the number.", t
def stack():
    n = R.sample("red blue green yellow white black orange purple grey pink".split(), 9); L = n[:3]; k = 3; q = f"Three plates are stacked: {L[0]} at the bottom, {L[1]} in the middle, {L[2]} on top."
    for _ in range(R.randint(4, 7)):
        if (R.random() < .55 or len(L) < 2) and k < 9: q += f" A {n[k]} plate is put on top."; L.append(n[k]); k += 1
        elif len(L) > 1: q += " The top plate is taken away."; L.pop()
    p = R.randint(1, min(3, len(L))); return q + f" What colour is the {'top plate' if p == 1 else o(p) + ' plate from the top'}? Answer with just the colour.", L[-p]
T = [letter_pos, lift, handshakes, queue, bulbs, painted, coins, think, circle_out, socks, skyline, stack]; S = set()
with open("data/novel.jsonl", "w") as f:
    for g in T:
        n = 0
        while n < 40:
            q, a = g()
            if q in S: continue
            S.add(q); f.write(json.dumps(dict(id=f"x_{g.__name__}-{n}", family="x_" + g.__name__, split="unseen", question=q, answer=str(a), answer_type="integer" if str(a).isdigit() else "word")) + "\n"); n += 1
