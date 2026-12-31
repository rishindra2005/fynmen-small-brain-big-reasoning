"""build_novel3.py: data/novel3.jsonl, a third set of puzzle designs (z_*), written on 31 Dec after all training. Used once: v3.0 against v4."""
import json, random, sys
R = random.Random(20261231); N = 25; P = "Asha Bala Chirag Deepa Esha Farhan Gopal Hema Irfan Jaya Kiran Lata".split(); NUM = " Answer with just the number."
def z_crates():
    c = R.choice([10, 12, 15, 20]); W = [R.randint(2, c-2) for _ in range(R.randint(6, 9))]; n, left = 1, c
    for w in W:
        if w > left: n += 1; left = c
        left -= w
    return f"Boxes come down a belt in this order, with weights in kg: {', '.join(map(str, W))}. They are packed in that order into crates that hold at most {c} kg each. If the next box does not fit into the current crate, that crate is closed for good and a new one is started. How many crates are used?" + NUM, n
def z_vote():
    C = R.sample(P, 3); V = [R.randint(8, 30) for _ in C]
    if len(set(V)) < 3 or 2*max(V) > sum(V): return
    lo = V.index(min(V)); a, b = [i for i in range(3) if i != lo]; k = R.randint(0, V[lo]); T = {C[a]: V[a]+k, C[b]: V[b]+V[lo]-k}
    if len(set(T.values())) < 2: return
    return f"In an election {C[0]} gets {V[0]} votes, {C[1]} gets {V[1]} and {C[2]} gets {V[2]}. Nobody has more than half, so the candidate with the fewest votes drops out. Of that candidate's voters, {k} now vote for {C[a]} and all the others vote for {C[b]}. Who wins? Answer with just the name.", max(T, key=T.get)
def z_candles():
    a, b = R.sample(range(1, 6), 2); h = R.randint(2, 8); m = R.randint(1, 8)
    if a < b: a, b = b, a
    x, y = m + a*h, m + b*h; return f"Two candles are lit at the same moment. The first is {x} cm tall and gets {a} cm shorter every hour. The second is {y} cm tall and gets {b} cm shorter every hour. After how many hours are they equally tall?" + NUM, h
def z_bus():
    s = R.randint(5, 20); x, S, L = s, [s], []
    for _ in range(R.randint(4, 6)): off = R.randint(0, min(x, 9)); on = R.randint(0, 9); x += on - off; S.append(x); L.append(f"{off} get off and {on} get on")
    q = R.choice([0, 1]); return f"A bus leaves the depot with {s} passengers. At the next stops, in order: {'; '.join(L)}. {['How many passengers are on the bus after the last of these stops?', 'What is the largest number of passengers on the bus between any two stops, counting the start and the end?'][q]}" + NUM, [x, max(S)][q]
def z_exam():
    n, g, l = R.choice([20, 25, 30, 40]), R.choice([3, 4, 5]), R.choice([1, 2]); r = R.randint(n//2, n-2); return f"A test has {n} questions. Every right answer gives {g} points and every wrong answer takes away {l} point{'s'*(l>1)}. {R.choice(P)} answers all the questions and ends with {g*r - l*(n-r)} points. How many answers are right?" + NUM, r
def z_log():
    a = R.randint(3, 6); m = R.choice([2, 3, 4, 5]); b = R.randint(7, 15); return f"Sawing a log into {a} pieces takes {m*(a-1)} minutes. Every cut takes the same time and only one piece is cut at a time. How many minutes does it take to saw the same kind of log into {b} pieces?" + NUM, m*(b-1)
def z_train():
    n = R.randint(6, 9); S = R.sample("Park Museum Harbour Market Temple Stadium College Airport Library Bridge".split(), n); i = x = R.randrange(n); a, b, c = R.randint(3, 11), R.randint(1, 5), R.randint(2, 7); x = (x + a - b + c) % n
    return f"A circular metro line has the stations {', '.join(S)}, in that order, and after {S[-1]} comes {S[0]} again. {R.choice(P)} gets on at {S[i]}, rides {a} stops forward, changes and rides {b} stop{'s'*(b>1)} back, then rides {c} stops forward again. At which station is the ride over? Answer with just the station name.", S[x]
def z_bricks():
    b = R.randint(10, 20); d = R.choice([1, 2]); r = R.randint(4, min(8, (b-1)//d)); s = sum(b - d*i for i in range(r))
    return f"Tins are stacked in a wall. The bottom row has {b} tins and every row has {d} fewer than the row below it. The wall is {r} rows high. How many tins are there in all?" + NUM, s
def z_change():
    p = R.randint(11, 480); n = 500; c = n - p; k = 0
    for v in (200, 100, 50, 20, 10, 5, 2, 1): k += c // v; c %= v
    return f"Something costs {p} rupees and is paid for with a 500-rupee note. The shop has plenty of 200, 100, 50, 20, 10, 5, 2 and 1 rupee notes and coins and gives the change with as few pieces as possible. How many notes and coins does it give back?" + NUM, k
def z_parking():
    f, h, cap = R.choice([20, 30, 40]), R.choice([10, 15, 20]), R.choice([80, 100, 120]); s = 60*R.randint(8, 12) + R.choice([0, 10, 20, 40]); m = R.randint(65, 560); e = s + m; pay = min(cap, f + h * -(-(m-60)//60))
    return f"A car park charges {f} rupees for the first hour and {h} rupees for every further hour, where a started hour counts as a full one. Nobody pays more than {cap} rupees a day. A car arrives at {s//60}:{s%60:02d} and leaves at {e//60}:{e%60:02d} on the same day. How many rupees does the driver pay?" + NUM, pay
def z_ladder():
    a, b, c = R.randint(2, 6), R.randint(3, 8), R.randint(4, 11); u = a - b + c
    if u < 1 or b > u + a or a > u: return
    return f"A painter stands on the middle rung of a ladder. The painter climbs up {a} rungs, comes down {b}, then climbs up {c} and is now on the top rung. How many rungs does the ladder have?" + NUM, 2*u + 1
def z_brothers():
    b, s = R.randint(1, 6), R.randint(1, 6); n = R.choice(P); boy = R.random() < .5
    B, S = (b + 1, s) if boy else (b, s + 1)
    x, y = (B, S - 1) if boy else (B - 1, S); return f"{n} is a {'boy' if boy else 'girl'} and has {b} brother{'s'*(b>1)} and {s} sister{'s'*(s>1)}. Now take one of {n}'s {'sisters' if boy else 'brothers'}: how many brothers does {'she' if boy else 'he'} have, multiplied by the number of sisters {'she' if boy else 'he'} has?" + NUM, x*y
rows, seen = [], set()
for f in [v for k, v in list(globals().items()) if k.startswith("z_")]:
    n = tries = 0
    while n < N and tries < 20000:
        tries += 1; r = f()
        if not r or r[0] in seen: continue
        seen.add(r[0]); a = str(r[1]); rows.append(dict(id=f"{f.__name__}-{n}", family=f.__name__, split="unseen", question=r[0], answer=a, answer_type="number" if a.isdigit() else "word")); n += 1
    assert n == N, f
open("data/novel3.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))
