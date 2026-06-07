"""Offline Benchmark: Mixed Scheduling vs Disjoint Scheduling

128 requests submitted simultaneously (offline).
- Mixed: prefill and decode in the same forward pass (continuous batching)
- Disjoint: prefill-only or decode-only per step (no overlap)

Compares per-request completion latency and total throughput.
Each mode runs in a fresh subprocess for fair comparison.
"""

import json
import subprocess
import sys

BENCH_SCRIPT = r"""
import json, os, sys, time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    mixed = sys.argv[1] == "mixed"
    num_seqs = int(sys.argv[2])
    seed(0)
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=True, max_model_len=4096)
    llm.scheduler.mixed_batch = mixed

    # Pre-generate all requests deterministically
    requests = []
    for _ in range(num_seqs):
        prompt = [randint(0, 10000) for _ in range(randint(500, 1000))]
        max_tokens = randint(50, 100)
        requests.append((prompt, max_tokens))

    total_decode_tokens = sum(mt for _, mt in requests)

    # Submit all at once (offline)
    for prompt, mt in requests:
        llm.add_request(prompt, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=mt))

    step_log = []
    completion_times = {}
    t_start = time.perf_counter()

    while not llm.is_finished():
        t0 = time.perf_counter()
        pf, dc = llm.scheduler.schedule()
        all_seqs = pf + dc
        ids = llm.model_runner.call("run", pf, dc)
        llm.scheduler.postprocess(all_seqs, ids)
        dt = time.perf_counter() - t0
        stype = "mixed" if pf and dc else ("prefill" if pf else "decode")
        step_log.append((stype, len(pf), len(dc), dt * 1000))

        t_now = time.perf_counter() - t_start
        for seq in all_seqs:
            if seq.is_finished and seq.seq_id not in completion_times:
                completion_times[seq.seq_id] = t_now

    total_time = time.perf_counter() - t_start
    latencies = sorted(completion_times.values())

    print(json.dumps({
        "total_time_ms": total_time * 1000,
        "total_decode_tokens": total_decode_tokens,
        "total_steps": len(step_log),
        "prefill_steps": sum(1 for s in step_log if s[0] == "prefill"),
        "mixed_steps": sum(1 for s in step_log if s[0] == "mixed"),
        "decode_steps": sum(1 for s in step_log if s[0] == "decode"),
        "latencies_ms": [t * 1000 for t in latencies],
    }))

main()
"""


def pct(sorted_list, p):
    idx = int(len(sorted_list) * p / 100)
    return sorted_list[min(idx, len(sorted_list) - 1)]


def run_bench(mode, num_seqs):
    result = subprocess.run(
        [sys.executable, "-c", BENCH_SCRIPT, mode, str(num_seqs)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"Subprocess failed ({mode}):\n{result.stderr}", file=sys.stderr)
        sys.exit(1)
    lines = [l for l in result.stdout.strip().split("\n") if l.strip()]
    return json.loads(lines[-1])


def main():
    num_seqs = 128
    print(f"Offline Benchmark: {num_seqs} requests, input 500-1000 tok, output 50-100 tok")
    print(f"max_num_batched_tokens=16384 → prefill takes multiple steps")
    print()

    data_mixed = run_bench("mixed", num_seqs)
    data_disjoint = run_bench("static", num_seqs)

    # Side-by-side comparison
    metrics = []
    for label, d in [("Mixed", data_mixed), ("Disjoint", data_disjoint)]:
        lat = d["latencies_ms"]
        total_ms = d["total_time_ms"]
        tp = d["total_decode_tokens"] / total_ms * 1000
        metrics.append({
            "label": label,
            "total_ms": total_ms,
            "throughput": tp,
            "avg_lat": sum(lat) / len(lat),
            "p50_lat": pct(lat, 50),
            "p99_lat": pct(lat, 99),
            "pf": d["prefill_steps"],
            "mx": d["mixed_steps"],
            "dc": d["decode_steps"],
            "steps": d["total_steps"],
        })

    print(f"  {'':>20}  {'Mixed':>10}  {'Disjoint':>10}")
    print(f"  {'-'*46}")
    print(f"  {'Total time (ms)':>20}  {metrics[0]['total_ms']:>10.0f}  {metrics[1]['total_ms']:>10.0f}")
    print(f"  {'Throughput (tok/s)':>20}  {metrics[0]['throughput']:>10.0f}  {metrics[1]['throughput']:>10.0f}")
    print(f"  {'Steps (pf/mx/dc)':>20}  {metrics[0]['pf']:>3}/{metrics[0]['mx']:>2}/{metrics[0]['dc']:>3}  {metrics[1]['pf']:>3}/{metrics[1]['mx']:>2}/{metrics[1]['dc']:>3}")
    print(f"  {'Total steps':>20}  {metrics[0]['steps']:>10}  {metrics[1]['steps']:>10}")
    print()
    print(f"  {'Avg latency (ms)':>20}  {metrics[0]['avg_lat']:>10.0f}  {metrics[1]['avg_lat']:>10.0f}")
    print(f"  {'P50 latency (ms)':>20}  {metrics[0]['p50_lat']:>10.0f}  {metrics[1]['p50_lat']:>10.0f}")
    print(f"  {'P99 latency (ms)':>20}  {metrics[0]['p99_lat']:>10.0f}  {metrics[1]['p99_lat']:>10.0f}")

    # Latency improvement
    lat_m = data_mixed["latencies_ms"]
    lat_s = data_disjoint["latencies_ms"]
    earlier = sum(1 for m, s in zip(lat_m, lat_s) if m < s)
    print()
    print(f"  {earlier}/{num_seqs} requests completed earlier with mixed batch")


if __name__ == "__main__":
    main()
