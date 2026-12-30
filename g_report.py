"""g_report.py: adapter G vs adapter F inside the submitted solver, same 960 puzzles. Before G's own original-model rounds finish, reuse the original model's saved answers."""
import json, csv, random, collections, sys
sys.path.insert(0, "../submission"); from solve_v2 import key, extract_answer, vote, unanimous
E = [e for e in map(json.loads, open("data/novel.jsonl")) if e["family"] not in ("x_letter_pos", "x_handshakes")] + [e for e in map(json.loads, open("data/eval2.jsonl")) if e["split"] != "unseen"]
def load(r):
    T, O = collections.defaultdict(list), collections.defaultdict(list)
    for x in map(json.loads, open(f"runs/{r}/generations.jsonl")): (T if x.get("model", "original") == "tuned" else O)[x["id"]].append((extract_answer(x["text"]), x["n_tokens"], ""))
    return T, O
(TF, OF), (TG, OG), (_, ON) = load("duo"), load("duoG"), load("nov-base"); miss = 0
def orig(i):
    global miss
    g = OG[i] if len(OG[i]) >= 3 else OF[i] or ON[i][:3]; miss += not g; return g
dec = lambda t, o: t[0][0] if unanimous(t) else vote(o) or vote(t)
S = {"F in solver": lambda i: dec(TF[i], OF[i]), "G in solver": lambda i: dec(TG[i], [] if unanimous(TG[i]) else orig(i)), "F alone, 3 votes": lambda i: vote(TF[i]), "G alone, 3 votes": lambda i: vote(TG[i])}
F = collections.defaultdict(list); [F[e["split"], e["family"]].append(e["id"]) for e in E]; A = {e["id"]: e["answer"] for e in E}; M = {n: {i: key(f(i)) == key(A[i]) for i in A} for n, f in S.items()}; print("samples per puzzle so far", collections.Counter(len(TG[i]) for i in A), "original answers missing", miss)
def sc(m, Z):
    s = collections.defaultdict(list); [s[k[0]].append(sum(m[i] for i in v) / len(v)) for k, v in Z.items()]; s = {k: sum(v) / len(v) for k, v in s.items()}; return s["seen"]**.3 * s["harder"]**.3 * s["unseen"]**.4, s
R = random.Random(0); BS = [{k: R.choices(v, k=len(v)) for k, v in F.items()} for _ in range(1000)]; b = "F in solver"; base = [sc(M[b], Z)[0] for Z in BS]
for n, m in M.items(): o, s = sc(m, F); d = sorted(sc(m, Z)[0] - z for Z, z in zip(BS, base)); print(f"{n:18} seen {s['seen']:.3f} harder {s['harder']:.3f} new {s['unseen']:.3f} combined {o:.3f}  change {o-sc(M[b],F)[0]:+.3f} [{d[25]:+.3f},{d[974]:+.3f}]")
for sp in ("seen", "harder", "unseen"):
    for n, T in (("F", TF), ("G", TG)): I = [e["id"] for e in E if e["split"] == sp]; u = [i for i in I if unanimous(T[i])]; print(sp, n, "agrees", len(u), "/", len(I), "right", round(sum(key(T[i][0][0]) == key(A[i]) for i in u) / max(1, len(u)), 3))
for k, v in F.items(): print(k[1].ljust(14), *[f"{sum(M[n][i] for i in v):3}" for n in M], "/", len(v))
