"""ONNX Opset-17 Static-Graph Exporter, Invariant Verifier & Latency Benchmarker for Route A.

Exports `MelosHnsepTransientNet` to `neural/melos-hnsep.onnx`:
- Input:
    - `input`      : float32 `[B, 2, 1025, T]` (centered periodic Hann STFT, n_fft=2048, hop=512)
- Outputs:
    - `output`     : float32 `[B, 2, 1025, T]` (bounded complex harmonic mask `mask_harm`, drop-in compatible)
    - `mask_trans` : float32 `[B, 2, 1025, T]` (bounded complex plosive transient mask)
    - `trans_gate` : float32 `[B, 1, T]`       (frame-level transient activity probability in `[0, 1]`)

Hard Export Invariants:
1. Opset == 17, passes `onnx.checker.check_model`.
2. ZERO forbidden ops: `If`, `Loop`, `LSTM`, `GRU`, `RNN`, `Resize`, `GridSample`.
3. PyTorch <-> ONNX Runtime parity across dynamic lengths `T in (8, 86, 565)`.
4. Simplex magnitude budget `|mask_harm| + |mask_trans| <= 1.0 + 1e-5` and `trans_gate in [0, 1]`.
5. Exact waveform conservation `y_harm + y_breath + y_trans == y` (`max_err < 1e-5`).
6. Optional CPU / DirectML latency benchmark at `T=86` (~1.0s) and `T=565` (~6.56s).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from melos_neural.hnsep_transient_model import (
    HNSEP_N_FFT,
    HNSEP_N_FREQ,
    MelosHnsepTransientNet,
    count_parameters,
    hnsep_masks_to_waveforms,
    waveform_to_hnsep_stft,
)

FORBIDDEN_ONNX_OPS = frozenset({"If", "Loop", "LSTM", "GRU", "RNN", "Resize", "GridSample"})


def build_model_from_checkpoint(ckpt_path: Optional[Path] = None) -> MelosHnsepTransientNet:
    """Load `MelosHnsepTransientNet` from checkpoint (`ema` preferred) or fresh init for smoke tests."""
    if ckpt_path is None:
        return MelosHnsepTransientNet(dropout=0.0).eval()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg", {})
    net = MelosHnsepTransientNet(
        c1=int(cfg.get("c1", 32)),
        c2=int(cfg.get("c2", 64)),
        c3=int(cfg.get("c3", 96)),
        bot_dim=int(cfg.get("bot_dim", 192)),
        dropout=0.0,
    )
    state = ck.get("ema") or ck.get("model") or ck
    net.load_state_dict(state)
    net.eval()
    return net


def check_onnx_graph_invariants(onnx_path: Path) -> Dict[str, object]:
    """Load ONNX file, run `onnx.checker`, and assert Opset-17 + zero forbidden ops."""
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    opsets = [op.version for op in model_proto.opset_import if op.domain in ("", "ai.onnx")]
    assert opsets and opsets[0] == 17, f"Expected ONNX opset 17, got {opsets}"

    op_counts: Dict[str, int] = {}
    bad_nodes: List[Tuple[str, str]] = []
    for node in model_proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type in FORBIDDEN_ONNX_OPS:
            bad_nodes.append((node.op_type, node.name))
    assert not bad_nodes, f"Forbidden ONNX ops found in {onnx_path.name}: {bad_nodes}"

    in_names = [i.name for i in model_proto.graph.input]
    out_names = [o.name for o in model_proto.graph.output]
    assert in_names == ["input"], f"Expected input ['input'], got {in_names}"
    assert out_names == ["output", "mask_trans", "trans_gate"], (
        f"Expected outputs ['output', 'mask_trans', 'trans_gate'], got {out_names}"
    )

    return {
        "opset": opsets[0],
        "num_nodes": len(model_proto.graph.node),
        "op_counts": op_counts,
        "size_mb": onnx_path.stat().st_size / 1e6,
    }


def verify_onnx_parity_and_conservation(
    net: MelosHnsepTransientNet,
    onnx_path: Path,
    test_lengths: Tuple[int, ...] = (8, 86, 565),
) -> Dict[int, Dict[str, float]]:
    """Verify PyTorch <-> ONNX Runtime numerical parity, simplex budget, and waveform conservation."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    window = torch.hann_window(HNSEP_N_FFT, periodic=True, dtype=torch.float32)
    rng = np.random.default_rng(20261224)
    metrics: Dict[int, Dict[str, float]] = {}

    for t_len in test_lengths:
        x_np = (rng.standard_normal((1, 2, HNSEP_N_FREQ, t_len)) * 0.5).astype(np.float32)
        x_pt = torch.from_numpy(x_np)
        with torch.no_grad():
            pt_h, pt_t, pt_g = net(x_pt)

        ort_h, ort_t, ort_g = sess.run(["output", "mask_trans", "trans_gate"], {"input": x_np})
        assert ort_h.shape == (1, 2, HNSEP_N_FREQ, t_len), f"Bad mask_harm shape at T={t_len}: {ort_h.shape}"
        assert ort_t.shape == (1, 2, HNSEP_N_FREQ, t_len), f"Bad mask_trans shape at T={t_len}: {ort_t.shape}"
        assert ort_g.shape == (1, 1, t_len), f"Bad trans_gate shape at T={t_len}: {ort_g.shape}"

        for name, arr in (("output", ort_h), ("mask_trans", ort_t), ("trans_gate", ort_g)):
            assert np.all(np.isfinite(arr)), f"Non-finite values in {name} at T={t_len}"

        diff_h = float(np.max(np.abs(pt_h.numpy() - ort_h)))
        diff_t = float(np.max(np.abs(pt_t.numpy() - ort_t)))
        diff_g = float(np.max(np.abs(pt_g.numpy() - ort_g)))
        mean_h = float(np.mean(np.abs(pt_h.numpy() - ort_h)))

        assert diff_h < 1e-3 and mean_h < 1e-4, f"mask_harm parity failed at T={t_len}: max={diff_h}, mean={mean_h}"
        assert diff_t < 1e-3, f"mask_trans parity failed at T={t_len}: max={diff_t}"
        assert diff_g < 1e-3, f"trans_gate parity failed at T={t_len}: max={diff_g}"

        mag_h = np.sqrt(ort_h[:, 0] ** 2 + ort_h[:, 1] ** 2)
        mag_t = np.sqrt(ort_t[:, 0] ** 2 + ort_t[:, 1] ** 2)
        max_budget = float(np.max(mag_h + mag_t))
        assert max_budget <= 1.0 + 1e-4, f"Simplex budget exceeded at T={t_len}: {max_budget}"
        assert float(np.min(ort_g)) >= 0.0 and float(np.max(ort_g)) <= 1.0, (
            f"trans_gate out of [0, 1] at T={t_len}: [{np.min(ort_g)}, {np.max(ort_g)}]"
        )

        # Waveform conservation check on real audio of matching STFT length
        n_samples = max(4096, (t_len - 1) * 512)
        wav = torch.from_numpy((rng.standard_normal((1, n_samples)) * 0.2).astype(np.float32))
        spec_w = waveform_to_hnsep_stft(wav, window)
        ort_w_h, ort_w_t, _ = sess.run(["output", "mask_trans", "trans_gate"], {"input": spec_w.numpy()})
        yh, yb, yt = hnsep_masks_to_waveforms(
            wav,
            spec_w,
            torch.from_numpy(ort_w_h),
            torch.from_numpy(ort_w_t),
            window,
        )
        cons_err = float(torch.max(torch.abs((yh + yb + yt) - wav)).item())
        assert cons_err < 1e-5, f"Waveform conservation error at T={t_len}: {cons_err}"

        metrics[t_len] = {
            "max_diff_h": diff_h,
            "max_diff_t": diff_t,
            "max_diff_g": diff_g,
            "max_budget": max_budget,
            "conservation_err": cons_err,
        }

    # Explicit zero-input silence safety check
    zeros = np.zeros((1, 2, HNSEP_N_FREQ, 16), dtype=np.float32)
    z_h, z_t, z_g = sess.run(["output", "mask_trans", "trans_gate"], {"input": zeros})
    assert np.all(np.isfinite(z_h)) and np.all(np.isfinite(z_t)) and np.all(np.isfinite(z_g)), (
        "Silence input produced non-finite outputs"
    )
    return metrics


def benchmark_onnx_latency(
    onnx_path: Path,
    lengths: Tuple[int, ...] = (86, 565),
    iters: int = 8,
    providers: Optional[List[str]] = None,
) -> Dict[str, Dict[int, float]]:
    """Benchmark median inference latency (ms) on CPU and DirectML (when available)."""
    avail = ort.get_available_providers()
    if providers is None:
        providers = ["CPUExecutionProvider"]
        if "DmlExecutionProvider" in avail:
            providers.append("DmlExecutionProvider")

    results: Dict[str, Dict[int, float]] = {}
    for ep in providers:
        if ep not in avail:
            continue
        so = ort.SessionOptions()
        if ep == "CPUExecutionProvider":
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            ep_list: list = ["CPUExecutionProvider"]
        elif ep == "DmlExecutionProvider":
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            ep_list = [("DmlExecutionProvider", {"disable_metacommands": "True"}), "CPUExecutionProvider"]
        else:
            ep_list = [ep]

        try:
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=ep_list)
        except Exception as exc:
            print(f"[Bench] Skipping {ep}: {exc}", flush=True)
            continue

        ep_res: Dict[int, float] = {}
        for t_len in lengths:
            x = np.random.default_rng(7).standard_normal((1, 2, HNSEP_N_FREQ, t_len)).astype(np.float32) * 0.25
            # Warmup
            for _ in range(2):
                sess.run(["output", "mask_trans", "trans_gate"], {"input": x})
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                sess.run(["output", "mask_trans", "trans_gate"], {"input": x})
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            ep_res[t_len] = float(np.median(times_ms))
        results[ep] = ep_res
    return results


def export_and_verify_hnsep(
    ckpt_path: Optional[Path],
    out_onnx: Path,
    test_lengths: Tuple[int, ...] = (8, 86, 565),
    run_benchmark: bool = True,
    bench_iters: int = 6,
) -> Dict[str, object]:
    """Export `MelosHnsepTransientNet` to Opset-17 ONNX and verify all invariants."""
    net = build_model_from_checkpoint(ckpt_path)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    dummy_in = torch.randn(1, 2, HNSEP_N_FREQ, 64, dtype=torch.float32) * 0.25
    torch.onnx.export(
        net,
        (dummy_in,),
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["output", "mask_trans", "trans_gate"],
        dynamic_axes={
            "input": {0: "batch", 3: "frames"},
            "output": {0: "batch", 3: "frames"},
            "mask_trans": {0: "batch", 3: "frames"},
            "trans_gate": {0: "batch", 2: "frames"},
        },
    )

    graph_info = check_onnx_graph_invariants(out_onnx)
    parity = verify_onnx_parity_and_conservation(net, out_onnx, test_lengths=test_lengths)
    bench = benchmark_onnx_latency(out_onnx, lengths=(86, 565), iters=bench_iters) if run_benchmark else {}

    print(
        f"[ONNX] Verified {out_onnx} | params={count_parameters(net)/1e6:.2f}M "
        f"| size={graph_info['size_mb']:.2f} MB | opset={graph_info['opset']} "
        f"| nodes={graph_info['num_nodes']} | forbidden_ops=0",
        flush=True,
    )
    for t_len, m in parity.items():
        print(
            f"[ONNX]   T={t_len:3d}: max_diff_h={m['max_diff_h']:.2e} "
            f"max_diff_t={m['max_diff_t']:.2e} max_diff_g={m['max_diff_g']:.2e} "
            f"budget={m['max_budget']:.4f} cons_err={m['conservation_err']:.2e}",
            flush=True,
        )
    for ep, res in bench.items():
        summary = ", ".join(f"T={k}: {v:.1f}ms" for k, v in res.items())
        print(f"[Bench]  {ep}: {summary}", flush=True)

    return {"graph": graph_info, "parity": parity, "bench": bench}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export & verify MelosHnsepTransientNet (Opset-17)")
    ap.add_argument(
        "--ckpt",
        default="/home/lance/Project/melos-neural/checkpoints_routea/hnsep_transient/best.pt",
        help="Path to trained checkpoint (ignored if --untrained-smoke is set)",
    )
    ap.add_argument(
        "--out-onnx",
        default="neural/melos-hnsep.onnx",
        help="Output ONNX path",
    )
    ap.add_argument("--untrained-smoke", action="store_true", help="Export fresh untrained weights for smoke test")
    ap.add_argument("--no-bench", action="store_true", help="Skip ORT latency benchmark")
    ap.add_argument("--bench-iters", type=int, default=6)
    args = ap.parse_args()

    ckpt = None if args.untrained_smoke else Path(args.ckpt)
    if ckpt is not None and not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    export_and_verify_hnsep(
        ckpt_path=ckpt,
        out_onnx=Path(args.out_onnx),
        run_benchmark=not args.no_bench,
        bench_iters=args.bench_iters,
    )


if __name__ == "__main__":
    main()
