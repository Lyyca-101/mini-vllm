"""Quantify the CUDA-graph-recoverable fraction of the eager extend forward.

The extend profile (docs/kernel_notes/extend_kernel_breakdown.md) shows the
b4/p128 prefill forward at ~130 ms of which ~56 ms is eager launch gaps. The
engine today graphs only decode shapes; this PoC stands up the full 48-layer
CUTLASS stack standalone, runs the same 512-token forward eagerly and inside
a captured CUDA graph, and times both. The replay/eager ratio is the upper
bound a bucketed prefill-graph implementation could recover, before that
engineering is committed to.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Time the 48-layer prefill stack eagerly vs under CUDA graph "
            "replay (standalone, engine-free PoC)."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--bench-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260940)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch

    from nanovllm.layers.rotary_embedding import get_rope
    from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
    from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
    from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
    from nanovllm.utils.qwen3_moe_loader import load_qwen3_moe_layer_weights

    if not torch.cuda.is_available():
        print("error: CUDA is required for the extend graph PoC", file=sys.stderr)
        return 2

    device = torch.device("cuda")
    spec = Qwen3MoeCheckpointSpec.from_json(
        args.model_dir / "config.json"
    )
    model_file = args.model_dir / "model.safetensors"
    backend = Qwen3MoeCutlassBackend("auto")

    started = time.perf_counter()
    layers = {}
    for layer_index in range(spec.num_hidden_layers):
        layers[layer_index] = Qwen3MoeDecoderLayer(
            spec,
            load_qwen3_moe_layer_weights(model_file, spec, layer_index, device),
            backend,
            eps=spec.rms_norm_eps,
        )
    load_ms = (time.perf_counter() - started) * 1000

    rotary = get_rope(
        spec.head_dim,
        spec.head_dim,
        spec.max_position_embeddings,
        spec.rope_theta,
    ).to(device)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    static_hidden = torch.randn(
        (args.tokens, spec.hidden_size),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).to(torch.float16)
    static_positions = torch.arange(
        args.tokens, dtype=torch.int64, device=device
    )

    def forward(hidden: torch.Tensor) -> torch.Tensor:
        current = hidden
        for layer_index in range(spec.num_hidden_layers):
            outputs = layers[layer_index](
                current, static_positions, rotary.cos_sin_cache
            )
            current = outputs.block_output
        return current

    def timed(fn, iters: int) -> tuple[list[float], torch.Tensor]:
        result = None
        for _ in range(args.warmup_iters):
            result = fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        return samples, result

    with torch.inference_mode():
        eager_samples, eager_output = timed(
            lambda: forward(static_hidden), args.bench_iters
        )

        # Capture the identical forward; static input buffer, graph-private
        # intermediates. Replay overwrites the same output allocation.
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            forward(static_hidden)
        torch.cuda.current_stream().wait_stream(capture_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay_output = forward(static_hidden)
        torch.cuda.synchronize()
        replay_samples, _ = timed(lambda: graph.replay(), args.bench_iters)

    eager_sorted = sorted(eager_samples)
    replay_sorted = sorted(replay_samples)
    eager_p50 = eager_sorted[len(eager_sorted) // 2]
    replay_p50 = replay_sorted[len(replay_sorted) // 2]

    def git_commit() -> str | None:
        try:
            return subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True, cwd=str(repo_root),
            ).stdout.strip()
        except Exception:
            return None

    payload = {
        "benchmark_kind": "extend_graph_poc",
        "schema_version": 1,
        "git_commit": git_commit(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "config": {
            "model": str(args.model_dir),
            "tokens": args.tokens,
            "num_layers": spec.num_hidden_layers,
            "warmup_iters": args.warmup_iters,
            "bench_iters": args.bench_iters,
            "load_ms": load_ms,
        },
        "eager_ms": {
            "p50": eager_p50,
            "min": min(eager_samples),
            "mean": sum(eager_samples) / len(eager_samples),
        },
        "graph_replay_ms": {
            "p50": replay_p50,
            "min": min(replay_samples),
            "mean": sum(replay_samples) / len(replay_samples),
        },
        "speedup_p50": eager_p50 / replay_p50,
        "replay_matches_eager": bool(
            torch.equal(replay_output, eager_output)
        ),
    }
    print(json.dumps(payload, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"written to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
