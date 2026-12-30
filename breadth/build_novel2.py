"""build_novel2.py: data/novel2.jsonl, a SECOND set of puzzle designs (y_*) that no model, prompt or rule here was tuned on. Used once, for the final choice."""
import json, random, itertools, sys
R = random.Random(20261230); N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
P = "Asha Bala Chirag Deepa Esha Farhan Gopal Hema Irfan Jaya Kiran Lata".split(); NUM = " Answer with just the number."
def hm(t): return f"{t//60}:{t%60:02d}"
def y_league():
    T = R.sample(["Lions", "Hawks", "Bears", "Sharks", "Wolves", "Eagles"], 4); w, d = R.choice([(3, 1), (2, 1), (4, 2)]); pts, L = {}, []
    for t in T:
        a, b, c = R.randint(0, 5), R.randint(0, 4), R.randint(0, 4); pts[t] = a*w + b*d; L.append(f"The {t} won {a}, drew {b} and lost {c}.")
    if len(set(pts.values())) < 4: return
    k = R.choice([0, 1]); return f"In a league a win earns {w} points, a draw {d} point{'s'*(d>1)} and a loss nothing. {' '.join(L)} Which team has the {['most', 'second most'][k]} points? Answer with just the team name.", sorted(pts, key=pts.get)[-1-k]
def y_fence():
    g = R.choice([2, 3, 4, 5]); a, b = g*R.randint(3, 12), g*R.randint(3, 12)
    if R.random() < .5: return f"A rectangular garden is {a} m long and {b} m wide. Posts are placed all the way around its edge, {g} m apart, with a post at every corner. How many posts are needed?" + NUM, 2*(a+b)//g
    return f"Lamps stand on both sides of a straight road {a*5} m long, {g} m apart, including one at each end on each side. How many lamps are there?" + NUM, 2*(a*5//g+1)
def y_cards():
    n = R.randint(5, 7); C = R.sample(["ace", "king", "queen", "jack", "ten", "nine", "eight", "seven"], n); s = C[:]; L = []
    for _ in range(R.randint(3, 5)):
        o = R.randint(0, 2)
        if o == 0: s.append(s.pop(0)); L.append("The top card is moved to the bottom.")
        elif o == 1: s.insert(0, s.pop()); L.append("The bottom card is moved to the top.")
        else: s[0], s[1] = s[1], s[0]; L.append("The top two cards swap places.")
    k = R.randint(0, 2); return f"A pile of cards is, from top to bottom: {', '.join(C)}. {' '.join(L)} Which card is now {['on top', 'second from the top', 'third from the top'][k]}? Answer with just the card.", s[k]
def y_bottles():
    n, k = R.randint(10, 40), R.randint(3, 5); t, e = n, n
    while e >= k: t += e//k; e = e//k + e % k
    return f"A shop gives 1 full bottle of juice in exchange for {k} empty bottles. You buy {n} full bottles, and keep exchanging empties whenever you can. How many bottles of juice can you drink in total?" + NUM, t
def y_snail():
    u = R.randint(3, 7); d = R.randint(1, u-1); h = R.randint(10, 30); p, day = 0, 0
    while 1:
        day += 1; p += u
        if p >= h: break
        p -= d
    return f"A snail is at the bottom of a well {h} m deep. Each day it climbs {u} m and each night it slips back {d} m. On which day does it first reach the top?" + NUM, day
def y_sticks():
    n = R.randint(5, 30); k, nm = R.choice([(3, "triangles"), (4, "squares"), (6, "hexagons")])
    if R.random() < .5: return f"Matchsticks are laid to make a row of {nm}, each sharing one side with the next. Each side is one matchstick. How many matchsticks are needed for {n} {nm}?" + NUM, (k-1)*n + 1
    m = (k-1)*n + 1 + R.randint(0, k-2); return f"Matchsticks are laid to make a row of {nm}, each sharing one side with the next. Each side is one matchstick. What is the largest number of {nm} that can be made with {m} matchsticks?" + NUM, n
def y_code():
    c = [R.randint(1, 9) for _ in range(3)]
    if len(set(c)) < 3: return
    F = [(f"The three digits add up to {sum(c)}.", lambda x: sum(x) == sum(c)), (f"The first digit is {abs(c[0]-c[1])} {'more' if c[0]>c[1] else 'less'} than the second.", lambda x: x[0]-x[1] == c[0]-c[1]),
         (f"The last digit is {'even' if c[2]%2==0 else 'odd'}.", lambda x: x[2] % 2 == c[2] % 2), (f"The first and last digits multiply to {c[0]*c[2]}.", lambda x: x[0]*x[2] == c[0]*c[2]), (f"The largest digit is in the {['first', 'second', 'third'][c.index(max(c))]} place.", lambda x: x[c.index(max(c))] == max(x))]
    F = R.sample(F, 4); S = [x for x in itertools.permutations(range(1, 10), 3) if all(f(x) for _, f in F)]
    return (f"A lock has a three-digit code made of different digits from 1 to 9. {' '.join(t for t, _ in F)} What is the code? Answer with just the three-digit number.", "".join(map(str, c))) if len(S) == 1 else None
def y_wordops():
    W = R.choice("PLANET GARDEN BRIDGE CASTLE WINDOW MARKET SILVER THUNDER ORCHARD PICTURE".split()); s, L = list(W), []
    for o in R.sample(range(5), 3):
        if o == 0: s.reverse(); L.append("reverse it")
        elif o == 1: s[0], s[-1] = s[-1], s[0]; L.append("swap the first and last letters")
        elif o == 2: k = R.randint(2, 4); s.pop(k-1); L.append(f"delete the {['', '', '2nd', '3rd', '4th'][k]} letter")
        elif o == 3: s.append(s.pop(0)); L.append("move the first letter to the end")
        else: s = [c for c in s if c not in "AEIOU"]; L.append("remove all vowels (A, E, I, O, U)")
    return f"Start with the word {W}. Do these steps in order, each on the result of the one before: {'; '.join(L)}. What do you get? Answer with just the letters.", "".join(s)
def y_meeting():
    I = [(60*R.randint(9, 12)+R.choice([0, 15, 30, 45]), 60*R.randint(13, 17)+R.choice([0, 15, 30, 45])) for _ in range(3)]; n = R.sample(P, 3); a, b = max(i[0] for i in I), min(i[1] for i in I)
    return " ".join(f"{x} is free from {hm(i[0])} to {hm(i[1])}." for x, i in zip(n, I)) + " For how many minutes are all three free at the same time?" + NUM, b - a
def y_rule():
    s = x = R.randint(20, 90); a, lim = R.choice([1, 3, 5]), R.choice([4, 6, 8]); k = 0
    while x >= lim and k < 20: x = x//2 if x % 2 == 0 else x + a; k += 1
    if k > 12: return
    return f"Take the number {s}. If it is even, halve it; if it is odd, add {a}. Keep repeating this and stop as soon as the number is less than {lim}. How many times was the rule applied?" + NUM, k
def y_ferry():
    c, n = R.randint(3, 6), R.randint(12, 40); k, m = 1, c
    while m < n: k += 2; m += c - 1
    return f"{n} people want to cross a river. The only boat holds {c} people at most and one of them must row it, including on the way back. What is the smallest number of crossings (each way counts as one) to get everyone across?" + NUM, k
def y_fold():
    f, h = R.randint(2, 5), R.randint(1, 9)
    if R.random() < .5: return f"A sheet of paper is folded in half {f} times, one after another. Then {h} hole{'s are' if h>1 else ' is'} punched through all the layers, away from the folds. How many holes are there when the sheet is opened out?" + NUM, h * 2**f
    return f"A ribbon is folded in half {f} times, always bringing its two ends together. It is then cut straight across once in the middle of the folded bundle. How many pieces of ribbon are there?" + NUM, 2**f + 1
rows, seen = [], set()
for f in [v for k, v in list(globals().items()) if k.startswith("y_")]:
    n = tries = 0
    while n < N and tries < 5000:
        tries += 1; r = f()
        if not r or r[0] in seen: continue
        seen.add(r[0]); a = str(r[1]); rows.append(dict(id=f"{f.__name__}-{n}", family=f.__name__, split="unseen", question=r[0], answer=a, answer_type="number" if a.isdigit() else "text")); n += 1
open("data/novel2.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))
