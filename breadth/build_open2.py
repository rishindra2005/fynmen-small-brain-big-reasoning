"""build_open2.py -> data/open2_q.jsonl: extra openly licensed questions with a short answer key (the ORIGINAL Qwen then solves them in its own words).
ianncity/GLM-5.2-Logic-Puzzles (Apache-2.0): key = the one short bold answer in the reply; unclear ones dropped.  MiniMaxAI/SynLogic easy (MIT): English, short-answer types."""
import json, re, random, collections, pyarrow.parquet as pq
R = random.Random(12); RAW = "../work/raw/open2/"; out, seen, drop = [], set(), collections.Counter(); num = r"-?\d+(?:\.\d+)?"
ev = set()
for f in ("eval", "eval2", "novel", "fresh", "novel2"): ev |= {re.sub(r"\W+", "", json.loads(l)["question"].lower())[:90] for l in open(f"data/{f}.jsonl")}
def add(f, i, q, a):
    k = re.sub(r"\s+", "", q.lower()) if "syn" in f else re.sub(r"\W+", "", q.lower())[:90]
    if k in seen or k in ev or not 25 < len(q) < 1300 or not 0 < len(a) <= 40 or re.search(r"[\u3000-\u9fff]", q + a): drop[f + " dup/len"] += 1; return
    seen.add(k); out.append(dict(id=f"{f}-{i}", family=f, question=q, answer=a))
for i, l in enumerate(open(RAW + "glm.jsonl")):
    m = json.loads(l)["messages"]
    if len(m) != 2: drop["glm turns"] += 1; continue
    q, t = m[0]["content"].strip(), m[1]["content"].split("</think>")[-1]
    B = [b.strip(" .:*") for b in re.findall(r"\*\*(.+?)\*\*", t) if not b.strip().endswith(":")]; B = [b for b in B if len(b) <= 40 and not re.match(r"(step|day|\d+\.|note|option)\b", b, re.I)]
    if not B: drop["glm no bold"] += 1; continue
    N = [re.findall(num, re.sub(r"(?<=\d),(?=\d{3})", "", b)) for b in B]; quant = re.search(r"\b(how (many|much|old|long|far|fast)|what (number|percent\w*|fraction)|average|total|cost|sum)\b", q, re.I)
    if quant:
        v = {float(n[0]) for n in N if len(n) == 1}
        if len(v) != 1 or any(len(n) > 1 for n in N): drop["glm several numbers"] += 1; continue
        v = v.pop(); add("o_glm", i, q + " Answer with just the number.", f"{v:g}")
    else:
        w = {b.lower() for b in B}
        if len(w) != 1 or len(B[0].split()) > 3: drop["glm several words"] += 1; continue
        add("o_glm", i, q, B[0])
want = {"operation", "space_reasoning", "object_properties", "web_of_lies", "dyck_language_errors", "boolean_expressions", "buggy_tables", "cryptarithm", "time_sequence"}
for i, r in enumerate(pq.read_table(RAW + "syn_easy.parquet").to_pylist()):
    if r["data_source"] not in want: continue
    g = json.loads(r["extra_info"]["game_data_str"]); a = g["answer"]; a = a if isinstance(a, str) else json.dumps(a)
    q = re.sub(r"\\boxed\{\}|\x08oxed\{\}|\\boxed\{answer\}|\x08oxed\{answer\}", "the final ANSWER line", g["question"]).strip(); add("o_syn_" + r["data_source"], i, q, a.strip("$ "))
c = collections.Counter(); R.shuffle(out); keep = []
for r in out:
    if c[r["family"]] < (6000 if r["family"] == "o_glm" else 220): c[r["family"]] += 1; keep.append(r)
open("data/open2_q.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)); print(len(keep), dict(c)); print(dict(drop)); print(collections.Counter(bool(re.fullmatch(num, r["answer"])) for r in keep))
for f in c:
    for r in [r for r in keep if r["family"] == f][:3 if f == "o_glm" else 1]: print("##", f, "|", r["question"][:420], "=>", r["answer"])
for r in [r for r in keep if r["family"] == "o_glm"][3:25]: print("-", r["question"][:230], "=>", r["answer"])
