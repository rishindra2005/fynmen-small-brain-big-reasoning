"""duo_report.py: combined solver vs F100 voted, same 960 puzzles, official formula, paired bootstrap; and other ways to combine the same answers."""
import json, csv, random, collections
from solve_v2 import key, extract_answer, vote, unanimous, decide
E = [e for e in map(json.loads, open("data/novel.jsonl")) if e["family"] not in ("x_letter_pos", "x_handshakes")] + [e for e in map(json.loads, open("data/eval2.jsonl")) if e["split"] != "unseen"]; T, O = collections.defaultdict(list), collections.defaultdict(list)
for x in map(json.loads, open("runs/duo/generations.jsonl")): (T if x["model"] == "tuned" else O)[x["id"]].append((extract_answer(x["text"]), x["n_tokens"], x["text"]))
P = dict(csv.reader(open("runs/duo/predictions.csv"))); assert all(P[e["id"]] == decide(T[e["id"]], O[e["id"]]) for e in E); F1 = {**dict(csv.reader(open("runs/f100-eval2-local/predictions.csv"))), **dict(csv.reader(open("runs/nov-f100/predictions.csv")))}
S = {"F100, up to 5 votes": lambda i: F1[i], "combined (solve_duo)": lambda i: P[i], "pool all answers if split": lambda i: P[i] if unanimous(T[i]) else vote(O[i] + T[i]), "original only if it agrees 2+": lambda i: P[i] if unanimous(T[i]) or max(collections.Counter(key(x[0]) for x in O[i] if x[0]).values(), default=0) > 1 else vote(T[i]), "tuned only, 3 votes": lambda i: vote(T[i])}
F = collections.defaultdict(list); [F[e["split"], e["family"]].append(e["id"]) for e in E]; A = {e["id"]: e["answer"] for e in E}; M = {n: {i: key(f(i)) == key(A[i]) for i in A} for n, f in S.items()}
def sc(m, Z):
    s = collections.defaultdict(list); [s[k[0]].append(sum(m[i] for i in v) / len(v)) for k, v in Z.items()]; s = {k: sum(v) / len(v) for k, v in s.items()}; return s["seen"]**.3 * s["harder"]**.3 * s["unseen"]**.4, s
R = random.Random(0); BS = [{k: R.choices(v, k=len(v)) for k, v in F.items()} for _ in range(1000)]; b = list(S)[0]; base = [sc(M[b], Z)[0] for Z in BS]
for n, m in M.items(): o, s = sc(m, F); d = sorted(sc(m, Z)[0] - z for Z, z in zip(BS, base)); print(f"{n:30} seen {s['seen']:.3f} harder {s['harder']:.3f} new {s['unseen']:.3f} combined {o:.3f}  change {o-sc(M[b],F)[0]:+.3f} [{d[25]:+.3f},{d[974]:+.3f}]")
for k, v in F.items(): print(k[1].ljust(14), *[f"{sum(M[n][i] for i in v):3}" for n in M], "/", len(v))
I = json.load(open("runs/duo/run_info.json")); print({k: I[k] for k in ("n_params", "n_answered", "asked_original", "mean_generated_tokens", "wall_seconds")})
