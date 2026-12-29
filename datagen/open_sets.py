"""open_sets.py: GSM8K train (MIT) + AQuA-RAT train (Apache-2.0) -> data/open.jsonl. Keeps only short solutions whose final answer matches and whose every simple 'a op b = c' is true."""
import json, re, random, collections, pyarrow.parquet as pq
R = random.Random(3); RAW = "../work/raw/open/"; out = []; drop = collections.Counter(); num = r"-?\d+(?:\.\d+)?"
def eqs(t):  # (checked, all_true) for simple binary equations not embedded in longer expressions
    n = 0; t = re.sub(r"(?<=\d),(?=\d{3})", "", t).replace("×", "*").replace("÷", "/").replace("$", "")
    for m in re.finditer(rf"(?<![\d.*/+\-x)%^] )(?<![\d.*/+\-x)%^])({num})\s*([-+*/x])\s*({num})\s*=\s*({num})(?!\s*[*/x+\-%^(:\d]|\.\d)", t):
        a, o, b, c = float(m[1]), m[2], float(m[3]), float(m[4]); n += 1
        if o == "/" and b == 0: return n, False
        v = dict(zip("+-*x/", (a+b, a-b, a*b, a*b, a/b if b else 0)))[o]
        if abs(v - c) > max(0.011, 0.005 * abs(v)): return n, False
    return n, True
def add(f, i, q, s, a, ty): out.append(dict(id=f"{f}-{i}", family=f, src="open", question=q, solution=s.strip() + f"\nANSWER: {a}", answer=a, answer_type=ty))
for i, r in enumerate(pq.read_table(RAW + "gsm8k.parquet").to_pylist()):
    s, a = r["answer"].rsplit("####", 1); a = a.strip().replace(",", ""); s = re.sub(r"<<.*?>>", "", s)
    if not re.fullmatch(r"-?\d+", a) or not 40 < len(s) < 600 or not eqs(s)[1]: drop["gsm"] += 1; continue
    add("open_gsm8k", i, r["question"].strip() + " Answer with just the integer.", s, a, "integer")
seen = set()
for i, r in enumerate(pq.read_table(RAW + "aqua.parquet").to_pylist()):
    q, s, c = r["question"].strip(), r["rationale"].strip(), r["correct"]; L = s.splitlines(); k = re.sub(r"\W+", "", q.lower())[:90]
    m = re.search(r"(?:answer|option|choice|ans)[^A-Za-z0-9]*(?:is|option|:|-)?[^A-Za-z0-9]*([A-E])\W*$", L[-1], re.I) if L else None
    if not m or m[1].upper() != c or k in seen or not 30 < len(q) < 420 or not 50 < len(s) < 600: drop["aqua form"] += 1; continue
    body = "\n".join(l.strip() for l in L[:-1] if l.strip() and not re.match(r"(explanation|solution|sol)\W*$", l.strip(), re.I)); n, good = eqs(body)
    if n < 1 or not good or re.search(r"option|choice|http|\\|figure|diagram|[^\x00-\x7f₹×÷²–’‘“”√°]", body + q, re.I): drop["aqua sums/words"] += 1; continue
    op = [o.split(")", 1)[-1].strip() for o in r["options"]]; v = op["ABCDE".index(c)]; vn = re.search(num, v.replace(",", ""))
    if not vn or vn[0].lstrip("-") not in body.replace(",", ""): drop["aqua value not derived"] += 1; continue   # the worked value must appear in the working
    if len(set(op)) < 5: continue
    seen.add(k); al = "ABCDE"; add("open_aqua", i, q + "\nOptions: " + " ".join(f"({x}) {o}" for x, o in zip(al, op)) + "\nAnswer with just the letter of the correct option.", body + f"\n{v} is option {c}.", c, "word")
R.shuffle(out); json.dump
with open("data/open.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in out]
print(collections.Counter(r["family"] for r in out), dict(drop)); print(collections.Counter(r["answer"] for r in out if r["family"] == "open_aqua"))
for r in [r for r in out if r["family"] == "open_aqua"][:5] + [r for r in out if r["family"] == "open_gsm8k"][:1]: print("==", r["question"][:260], "\n>>", r["solution"][:380])
