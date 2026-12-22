"""Export a trained checkpoint to ONNX and benchmark CPU/GPU inference."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.model import build_model  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "ai_models"
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"


def _session(path: Path, providers: list[str], threads: int = 4):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def benchmark(
    path: Path,
    *,
    batch_size: int,
    providers: list[str],
    runs: int = 200,
    warmup: int = 20,
) -> dict | None:
    try:
        session = _session(path, providers, threads=4)
    except Exception as exc:
        return {"error": str(exc), "providers": providers, "batch_size": batch_size}
    input_name = session.get_inputs()[0].name
    shape = session.get_inputs()[0].shape
    channels = int(shape[1])
    x = np.random.randn(batch_size, channels, 11, 61).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {input_name: x})
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, {input_name: x})
        timings.append((time.perf_counter() - started) * 1000.0)
    timings.sort()
    median = statistics.median(timings)
    p95 = timings[int(0.95 * (len(timings) - 1))]
    return {
        "providers": session.get_providers(),
        "batch_size": batch_size,
        "median_ms": round(median, 3),
        "p95_ms": round(p95, 3),
        "throughput_per_s": round(1000.0 * batch_size / median, 1),
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=int, default=3, choices=(1, 3, 5))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    version = f"aegis-rd-v2-{args.sequence}f"
    checkpoint_path = args.checkpoint or MODEL_DIR / f"{version}.pt"
    output_path = args.output or MODEL_DIR / f"{version}.onnx"
    metadata_path = args.metadata or MODEL_DIR / f"{version}_metadata.json"

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return 2
    if not metadata_path.exists():
        print(f"Metadata not found: {metadata_path}")
        return 2

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(**config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    channels = int(config["in_channels"])
    dummy = torch.randn(1, channels, 11, 61)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["range_doppler"],
        output_names=["logits"],
        dynamic_axes={
            "range_doppler": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    # Numerical parity check.
    test_input = np.random.randn(8, channels, 11, 61).astype(np.float32)
    with torch.inference_mode():
        torch_output = model(torch.from_numpy(test_input)).numpy()
    session = _session(output_path, ["CPUExecutionProvider"], threads=4)
    ort_output = session.run(
        None, {session.get_inputs()[0].name: test_input}
    )[0]
    max_diff = float(np.max(np.abs(torch_output - ort_output)))
    print(f"Exported: {output_path}")
    print(f"Size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"Max abs parity error: {max_diff:.3e}")

    benchmark_results = {}
    if not args.skip_benchmark:
        available = ort.get_available_providers()
        benchmark_results["cpu_b1"] = benchmark(
            output_path, batch_size=1, providers=["CPUExecutionProvider"]
        )
        benchmark_results["cpu_b32"] = benchmark(
            output_path, batch_size=32, providers=["CPUExecutionProvider"]
        )
        if "CUDAExecutionProvider" in available:
            benchmark_results["cuda_b1"] = benchmark(
                output_path,
                batch_size=1,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            benchmark_results["cuda_b32"] = benchmark(
                output_path,
                batch_size=32,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / f"{version}_onnx_benchmark.json").write_text(
            json.dumps(benchmark_results, indent=2), encoding="utf-8"
        )
        print(json.dumps(benchmark_results, indent=2))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["onnx"] = {
        "path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "opset": args.opset,
        "max_abs_parity_error": max_diff,
        "benchmarks": benchmark_results,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
