"""guard.py RUN: halves the learning rate when answers narrow or the engine and trainer drift apart. Runs inside the session, once per round, at most once in 3 rounds. Never raises lr."""
import json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grpo; R = sys.argv[1]; once = "--once" in sys.argv; done = last = 0
J = lambda n: [json.loads(l) for l in open(R + "/" + n) if l.strip()] if os.path.exists(R + "/" + n) else []
def why(it, U, V):
    u = [x for x in U if x["step"] == it]; m = lambda k: sum(x[k] for x in u) / len(u)
    if u and m("entropy") < .05: return f"entropy {m('entropy'):.3f}"
    if u and m("kl") > .02: return f"kl {m('kl'):.3f}"
    if u and m("mismatch") > .05: return f"mismatch {m('mismatch'):.3f}"
    v = V[-2:]
    if len(v) == 2 and all(x["different_answers"] < 1.5 or x["top_opening"] > .3 or x["loops"] > .04 for x in v): return f"variety {v[-1]['different_answers']}, opening {v[-1]['top_opening']}, loops {v[-1]['loops']}"
while True:
    try:
        I = J("iters.jsonl"); it = I[-1]["it"] if I else 0
        if it > done:
            done = it; w = why(it, J("updates.jsonl"), J("diversity.jsonl")); k = grpo.knobs(R)
            if w and it - last >= 3 and k["lr"] > 4e-6: last = it; grpo.setk(R, lr=k["lr"] / 2); grpo.log(R, "alarms.jsonl", it=it, alarm=f"guard: {w}, lr {k['lr']:.1e} -> {k['lr']/2:.1e}")
            print(it, w, flush=True)
    except Exception as e: print("guard:", repr(e)[:200], flush=True)
    if once: break
    time.sleep(60)
