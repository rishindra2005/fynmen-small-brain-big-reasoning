"""weights_look.py: what each training step changed, from the LoRA files alone. dW = B A per module; exact norms, cosines and effective ranks through small matrices."""
import glob, json, os, re, sys, torch; from safetensors.torch import load_file; torch.set_num_threads(8)
def L(p): s = load_file(p + "/adapter_model.safetensors"); return {k[:-14]: (s[k].float(), s[k.replace("lora_A", "lora_B")].float()) for k in s if "lora_A" in k}
def sub(x, y): return {k: (torch.cat([x[k][0], y[k][0]]), torch.cat([x[k][1], -y[k][1]], 1)) for k in x}   # x - y as one low-rank product
def dot(x, y, k): return ((x[k][1].T @ y[k][1]) * (x[k][0] @ y[k][0].T)).sum().item()
def norm(x): return sum(dot(x, x, k) for k in x) ** .5
def cos(x, y): return sum(dot(x, y, k) for k in x) / (norm(x) * norm(y) + 1e-12)
def erank(x):   # how many directions the change uses (participation ratio), mean over modules
    r = []
    for A, B in x.values(): s = torch.linalg.svdvals(torch.linalg.qr(B)[1] @ torch.linalg.qr(A.T)[1].T) ** 2; r.append((s.sum() ** 2 / (s ** 2).sum()).item())
    return sum(r) / len(r)
def layers(x):
    d = {}
    for k in x: n = int(re.search(r"layers\.(\d+)", k)[1]); d[n] = d.get(n, 0) + dot(x, x, k)
    return [d[i] ** .5 for i in sorted(d)]
def kinds(x):
    d = {}
    for k in x: n = "mlp" if ".mlp." in k else "attention" if "self_attn" in k else "linear attention"; d[n] = d.get(n, 0) + dot(x, x, k)
    t = sum(d.values()); return {n: round(v / t, 2) for n, v in d.items()}
if __name__ == "__main__":
    N = {"F round 1": "../freeze/duo/adapter", "B (v3.0)": "../freeze/v3/adapter", "SFT": "data/start_c"}; X = {n: L(p) for n, p in N.items()}; start = X["SFT"]; ck = lambda p: sorted(glob.glob(p), key=lambda q: int(re.findall(r"(\d+)$", q)[0]))
    print("full change from the original model"); [print(f"  {n:10} size {norm(x):7.2f}  directions {erank(x):5.1f} of 32  where {kinds(x)}") for n, x in X.items()]; print("  cosine F-B %.3f, F-SFT %.3f, B-SFT %.3f" % (cos(X["F round 1"], X["B (v3.0)"]), cos(X["F round 1"], X["SFT"]), cos(X["B (v3.0)"], X["SFT"])))
    D = {}; [D.update({os.path.basename(p).replace("weights-", ""): sub(L(p), start)}) for p in ck("kaggle/line/live/a/weights-dpo-ckpt-*") + ck("kaggle/line/live/b/weights-grpo-it-*")]
    print("change since the SFT start"); s = norm(start); prev = None
    for n, x in D.items(): print(f"  {n:14} size {norm(x):6.3f} ({norm(x)/s:.1%} of SFT)  directions {erank(x):4.1f}  along SFT {cos(x, start):+.3f}  where {kinds(x)}" + (f"  with previous {cos(x, prev):+.3f}" if prev is not None and n[:3] == pn[:3] else "")); prev, pn = x, n
    d = [n for n in D if n[:3] == "dpo"]; g = [n for n in D if n[:4] == "grpo"]
    if d and g: print("  latest DPO change against latest GRPO change: cosine %+.3f" % cos(D[d[-1]], D[g[-1]]))
    json.dump({n: dict(layers=layers(x), size=norm(x), rank=erank(x)) for n, x in {**X, **D}.items()}, open("runs/weights_look.json", "w"))
