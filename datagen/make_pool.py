"""Pool of varied puzzles with checkable answers (Reasoning Gym + Udgam) for self-generated solutions. Run with python 3.12 + reasoning-gym."""
import json, sys, random, warnings; warnings.filterwarnings("ignore")
import reasoning_gym as rg
import pyarrow.parquet as pq
T = """aiw syllogism knights_knaves family_relationships time_intervals calendar_arithmetic number_sequence leg_counting zebra_puzzles needle_haystack
basic_arithmetic chain_sum gcd lcm fraction_simplification simple_equations products letter_counting caesar_cipher number_filtering number_sorting spell_backward
base_conversion power_function coin_flip dice color_cube_rotation modulo_grid propositional_logic circuit_logic gsm_symbolic jugs course_schedule string_manipulation
word_sorting count_primes count_bits simple_geometry advanced_geometry decimal_arithmetic number_format shortest_path string_insertion self_reference binary_alternation
isomorphic_strings ransom_note palindrome_partitioning list_functions simple_integration polynomial_equations word_sequence_reversal sentence_reordering letter_jumble""".split()
out = []
for t in T:
    try:
        for i, x in enumerate(rg.create_dataset(t, size=130, seed=2027)):
            a = str(x["answer"])
            if len(a) <= 60 and "\n" not in a and len(x["question"]) < 2500: out.append(dict(id=f"rg-{t}-{i}", family="rg_"+t, src="rg", question=x["question"].strip(), answer=a))
    except Exception as e: print("skip", t, repr(e)[:100])
U = pq.read_table("../work/raw/udgam_train.parquet").to_pylist(); random.Random(1).shuffle(U); c = {}
for r in U:
    if c.get(r["family"], 0) < 400: c[r["family"]] = c.get(r["family"], 0) + 1; out.append(dict(id=r["id"], family="u_"+r["family"], src="udgam", question=r["question"], answer=r["answer"]))
random.Random(2).shuffle(out)
with open("data/pool.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False)+"\n") for r in out]
print(len(out), "puzzles", len({r['family'] for r in out}), "families")
