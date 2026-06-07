import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams


def bench(num_seqs, llm, max_input_len=1024, max_output_len=1024):
    seed(0)
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len)) for _ in range(num_seqs)]

    llm.generate(["Warmup"], SamplingParams(max_tokens=1))
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = time.time() - t
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    return total_tokens, t, throughput


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    seq_counts = [128, 160, 192, 224, 256]

    print(f"{'seqs':>5} | {'tokens':>8} | {'time':>8} | {'tok/s':>8}")
    print("-" * 42)
    for n in seq_counts:
        total, elapsed, tp = bench(n, llm)
        print(f"{n:>5} | {total:>8} | {elapsed:>7.2f}s | {tp:>8.2f}")


if __name__ == "__main__":
    main()
