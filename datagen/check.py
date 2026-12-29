"""check.py MODULE [n]  - generate n per function, compare trace answer with independent truth, print token stats and one example."""
import sys, importlib, collections, glob, time; sys.path.insert(0, "datagen"); sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
from evaluate import normalize_answer; from tokenizers import Tokenizer
M = importlib.import_module(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 200; T = Tokenizer.from_file("../bakeoff/models/qwen35/tokenizer.json"); show = "-q" not in sys.argv
F = {k: v for k, v in vars(M).items() if k.startswith(("h_", "n_")) and callable(v) and v.__module__ == M.__name__}
for k, f in F.items():
    ok = sk = bad = 0; L = []; ans = collections.Counter(); t = time.time(); ex = None
    while ok + bad < n and sk < 200 * n and time.time() - t < 25:
        try: o = f()
        except M.Skip: sk += 1; continue
        q, a, ty, tr = o[:4]
        if not normalize_answer(a, ty) or (len(o) > 4 and normalize_answer(o[4], ty) != normalize_answer(a, ty)) or len(a) > 64: bad += 1; print("BAD", k, a, o[4:], q[:200]); continue
        ok += 1; L.append(len(T.encode(tr).ids)); ans[a] += 1; ex = o
    L.sort(); print(f"{k:16s} ok {ok} bad {bad} skip {sk} {ok/(time.time()-t):.0f}/s tokens med {L[len(L)//2] if L else 0} p95 {L[int(.95*len(L))] if L else 0} max {L[-1] if L else 0} | top answer {ans.most_common(1)}")
    if show and ex: print("   Q:", ex[0], "\n   T:", ex[3].replace("\n", "\n      "), "\n   A:", ex[1], "\n")
