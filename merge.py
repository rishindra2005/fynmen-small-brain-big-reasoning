"""merge.py --out DIR [--adapter A[:scale] ...]   text-only base + LoRA(s) -> one plain checkpoint (fp32 maths, bf16 on disk).
Several adapters are summed with their scales (e.g. a:0.5 b:0.5 averages two runs); scale<1 interpolates towards the base model."""
import argparse, json, os, re, shutil, glob, hashlib, torch
from safetensors import safe_open; from safetensors.torch import load_file, save_file
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="../bakeoff/models/qwen35"); ap.add_argument("--out", required=True); ap.add_argument("--adapter", nargs="*", default=[]); a = ap.parse_args()
W = {}
for f in sorted(glob.glob(a.base + "/*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            if k.startswith("model.language_model."): W["model." + k[len("model.language_model."):]] = h.get_tensor(k)
delta = {}
for s in a.adapter:
    p, _, sc = s.partition(":"); sc = float(sc or 1); cfg = json.load(open(p + "/adapter_config.json")); A = load_file(p + "/adapter_model.safetensors"); r = cfg["lora_alpha"] / cfg["r"]; used = 0
    for k in A:
        if k.endswith("lora_A.weight"):
            n = re.sub(r"^base_model\.model\.", "", k).replace(".lora_A.weight", ".weight"); d = A[k.replace("lora_A", "lora_B")].float() @ A[k].float() * r * sc
            assert n in W and W[n].shape == d.shape, n; assert torch.isfinite(d).all(), n; delta[n] = delta.get(n, 0) + d; used += 2
    assert used == len(A), "unused adapter tensors"; print(p, "scale", sc, "tensors", used)
rel = []
for n, d in delta.items(): rel.append((float(d.norm() / W[n].float().norm()), n)); W[n] = (W[n].float() + d).to(torch.bfloat16)
os.makedirs(a.out, exist_ok=True); W = {k: v.contiguous().to(torch.bfloat16) if v.is_floating_point() else v for k, v in W.items()}; save_file(W, a.out + "/model.safetensors", metadata={"format": "pt"})
c = json.load(open(a.base + "/config.json")); t = c["text_config"]; t.update(architectures=["Qwen3_5ForCausalLM"], tie_word_embeddings=True, dtype="bfloat16"); json.dump(t, open(a.out + "/config.json", "w"), indent=1)
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "LICENSE"):
    if os.path.exists(f"{a.base}/{f}"): shutil.copy(f"{a.base}/{f}", a.out)
# Without the vision config, "Qwen2Tokenizer" loads a class that splits a few non-English strings differently; name the right one.
tc = json.load(open(a.out + "/tokenizer_config.json")); tc["tokenizer_class"] = "Qwen3_5Tokenizer"; json.dump(tc, open(a.out + "/tokenizer_config.json", "w"), indent=1, ensure_ascii=False)
n = sum(v.numel() for v in W.values()); print(f"params {n:,}  sha256 {hashlib.sha256(open(a.out+'/model.safetensors','rb').read()).hexdigest()}"); assert n <= 2_000_000_000
if rel: rel.sort(); print("largest relative weight changes:", [(round(x, 4), k) for x, k in rel[-4:]], "median", round(rel[len(rel)//2][0], 4))
