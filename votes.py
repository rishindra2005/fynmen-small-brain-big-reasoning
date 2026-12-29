"""votes.py OUTDIR [--data F]: objective for different vote limits, replayed from logged samples with solve.py's own vote rule."""
import json, collections, sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True
sys.path.append(H + "/../starter_kit/small_brain_big_reasoning_starter_kit"); sys.path.insert(0, H)
from solve import key, extract_answer; from evaluate import score
d = sys.argv[1]; data = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else H + "/data/eval.jsonl"
E = [json.loads(l) for l in open(data)]; G = collections.defaultdict(list); [G[g["id"]].append((extract_answer(g["text"]), g["n_tokens"])) for g in map(json.loads, open(d + "/generations.jsonl"))]
for most in (1, 3, 5, 7, 9, 13, 17):
    if most > max(map(len, G.values())): break
    P = {}; tok = 0
    for i, g in G.items(): g = g[:most]; tok += sum(n for _, n in g); c = collections.Counter(key(a) for a, _ in g if a); m = max(c.values()) if c else 0; P[i] = next((a for a, _ in g if a and c[key(a)] == m), "")
    o, s, _ = score(P, E); print(f"up to {most:2}: objective {o:.4f}", {k: round(v, 3) for k, v in s.items()}, "tokens/puzzle", round(tok / len(G)))
