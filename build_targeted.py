"""build_targeted.py: data/up_t = targeted curriculum sampled from the verified explicit-step pool (data/up_g), plus short single-operation drills and diverse replay."""
import json, random, collections, os, sys; sys.path.insert(0, "datagen"); sys.dont_write_bytecode = True
from tokenizers import Tokenizer; from explicit import P, L, DN
R = random.Random(909); T = Tokenizer.from_file("../bakeoff/models/qwen35/tokenizer.json"); load = lambda p: [json.loads(l) for l in open(p)]
G = load("data/up_g/train.jsonl"); R.shuffle(G); ev = {r["question"] for p in ("data/eval.jsonl", "data/eval2.jsonl", "data/up_g/val.jsonl") for r in load(p)}
want = dict(coding=560, h_coding=460, n_analogy=100, calendar=420, h_calendar=300, scheduling=230, h_scheduling=170, seating=200, h_seating=170, series=130, h_series=110, blood=60, h_blood=30, direction=40, h_direction=30, arith=50, h_arith=40, n_knights=70, n_one_truth=70)
c = collections.Counter(); out = []; rep = collections.Counter(); W = "PLANET GARDEN SILVER MONKEY WINDOW ORANGE BRIDGE CASTLE FLOWER JUNGLE MARKET NATURE POCKET QUARTZ RABBIT SUMMER TEMPLE VIOLIN WINTER YELLOW ZEBRA CLOUD RIVER STONE TIGER".split()
for r in G:
    n = len(T.encode(r["question"] + r["solution"]).ids) + 60
    if n > 760 or r["question"] in ev: continue
    f = r["family"]
    if f in want:
        if c[f] < want[f]: c[f] += 1; out.append(r)
    elif r["src"] == "self" and rep["self"] < 480 or r["src"] == "open" and rep["open"] < 160 or r["src"] == "own" and rep["own"] < 300: rep[r["src"]] += 1; out.append(r)
def drill(q, s, a, i): out.append(dict(id=f"drill-{i}", family="drill", src="own", question=q, solution=f"{s}\nANSWER: {a}", answer=a, answer_type="sequence"))
for i in range(200):   # single operations: compare two words letter by letter, wrap around, weekday steps
    k = i % 4; w = R.choice(W); d = R.choice([x for x in range(-9, 10) if x])
    if k == 0:
        sh = [R.randint(-6, 8) for _ in w]; u = "".join(L(P(a) + x) for a, x in zip(w, sh)); drill(f"How many places forward (+) or backward (-) does each letter move from {w} to {u}? Letters wrap around after Z, and each move is between -12 and +13. Answer with the moves separated by commas, no spaces, e.g. +1,-2,+0.", "\n".join(f"{a}{P(a)}->{b}{P(b)}: {P(b)}-{P(a)}={P(b)-P(a)}" + ("" if -12 <= P(b)-P(a) <= 13 else f", {'+26' if P(b)<P(a) else '-26'}={x}") + f" ({x:+d})" for a, b, x in zip(w, u, sh)), ",".join(f"{x:+d}" for x in sh), i)
    elif k == 1: u = "".join(L(P(a) + d) for a in w); drill(f"Move every letter of {w} {abs(d)} places {'forward' if d > 0 else 'backward'} in the alphabet, wrapping around. What word do you get? Answer with just the letters.", ", ".join(f"{a}{P(a)}{d:+d}={P(a)+d}" + ("" if 1 <= P(a)+d <= 26 else f"-26={P(a)+d-26}" if P(a)+d > 26 else f"+26={P(a)+d+26}") + f" {b}" for a, b in zip(w, u)) + ".", u, i)
    elif k == 2: n = R.randint(8, 400); s = R.randrange(7); e = (s + n) % 7; drill(f"Today is {DN[s]}. What day of the week is it after {n} days? Answer with just the day of the week.", f"{n} = 7 x {n//7} + {n%7}.\n{DN[s]}={s}, {s}+{n%7}={s+n%7}" + (f", {s+n%7}-7={e}" if s + n % 7 > 6 else "") + f", {DN[e]}.", DN[e], i)
    else: drill(f"Write {w} backwards. Answer with just the letters.", f"{' '.join(w)}\nLast to first: {' '.join(w[::-1])}.", w[::-1], i)
R.shuffle(out); os.makedirs("data/up_t", exist_ok=True); assert not {r["question"] for r in out} & ev
with open("data/up_t/train.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in out]
print(len(out), dict(c), dict(rep)); [print("--", r["question"][:150], "\n", r["solution"][:300]) for r in [x for x in out if x["family"] == "drill"][:4]]
