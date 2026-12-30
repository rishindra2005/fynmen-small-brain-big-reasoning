import sys, json, time, os
def main():
    seqs, lora, extra = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest
    if __name__ == "__main__":
        W = "../freeze/duo"; Q = [json.loads(l)["question"] for l in open("runs/votes_full/inputs.jsonl")][::7][:256]
        kw = dict(enable_lora=True, max_lora_rank=32, max_loras=1) if lora != "off" else {}
        llm = LLM(model=W + "/base", dtype="bfloat16", max_model_len=1800, gpu_memory_utilization=.8, max_num_seqs=seqs, generation_config="vllm", enable_prefix_caching=False, seed=0, **kw, **extra)
        t = time.time(); o = llm.generate(Q, SamplingParams(temperature=.6, max_tokens=300, ignore_eos=True), use_tqdm=False, lora_request=LoRARequest("p", 1, os.path.abspath(W + "/adapter")) if lora == "on" else None); d = time.time() - t
        print("BENCH", seqs, lora, extra, round(sum(len(x.outputs[0].token_ids) for x in o) / d), "tok/s", round(d), "s", flush=True)
if __name__ == "__main__": main()
