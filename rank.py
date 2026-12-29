"""rank.py: one table for all models. seen and harder from eval2, new = mean of 10 never-trained types; official formula, up to 5 votes, paired bootstrap against F100."""
import json, csv, os, sys, random, collections
sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); from evaluate import normalize_answer as nz; from solve import key
A = [e for e in map(json.loads, open("data/eval2.jsonl")) if e["split"] != "unseen"]; B = [e for e in map(json.loads, open("data/novel.jsonl")) if e["family"] not in ("x_letter_pos", "x_handshakes")]
RUN = {"F100 (submitted)": ("f100-eval2-local", "f100"), "F at 85%": ("sh-f85", "f85"), "F at 70%": ("sh-f70", "f70"), "halfway to targeted": ("mid-eval2", "mid"), "targeted": ("t2-eval2", "t2"), "last four layers": ("mixed-eval2", "mixed-selected"), "Kaggle average (F + earlier)": ("fmix-eval2", "fmix")}; M = {}
for n, (a, b) in RUN.items():
    pa, pb = f"runs/{a}/run_info.json", f"runs/nov-{b}/run_info.json"
    if not (os.path.exists(pa) and os.path.exists(pb)): continue
    rd = lambda r: dict(csv.reader(open(f"runs/{r}/predictions.csv"))); P, Q = rd(a), rd("nov-" + b)
    M[n] = {**{e["id"]: nz(P[e["id"]], e["answer_type"]) == nz(e["answer"], e["answer_type"]) != "" for e in A}, **{e["id"]: key(Q[e["id"]]) == key(e["answer"]) for e in B}}
F = collections.defaultdict(list); [F[e["split"], e["family"]].append(e["id"]) for e in A + B]
def sc(m, S):
    s = collections.defaultdict(list); [s[k[0]].append(sum(m[i] for i in v) / len(v)) for k, v in S.items()]; s = {k: sum(v) / len(v) for k, v in s.items()}; return s["seen"] ** .3 * s["harder"] ** .3 * s["unseen"] ** .4, s
R = random.Random(0); BS = [{k: R.choices(v, k=len(v)) for k, v in F.items()} for _ in range(1000)]; b = list(M)[0]; base = [sc(M[b], S)[0] for S in BS]
for n, m in M.items():
    o, s = sc(m, F); d = sorted(sc(m, S)[0] - z for S, z in zip(BS, base)); print(f"{n:22} seen {s['seen']:.3f}  harder {s['harder']:.3f}  new {s['unseen']:.3f}  combined {o:.3f}" + ("" if n == b else f"  vs F100 {o - sc(M[b], F)[0]:+.3f} [{d[25]:+.3f}, {d[974]:+.3f}]"))
