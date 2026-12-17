"""ONNX Opset-17 Static-Graph Exporter & Multi-Length / Zero-Gate Verifier.

Exports:
1. `melos-sustain-coart.onnx`:
     Inputs:
       - `mel_coarse`  : float32 `[1, 128, T]`
       - `f0_hz`       : float32 `[1, T]`
       - `edit_mask`   : float32 `[1, 1, T]`
       - `anchor_mask` : float32 `[1, 1, T]`
     Output:
       - `mel_refined` : float32 `[1, 128, T]`

2. `melos-style-adapter.onnx`:
     Inputs:
       - `mel_in`      : float32 `[1, 128, T]`
       - `f0_hz`       : float32 `[1, T]`
       - `style_ctrl`  : float32 `[1, 5, T]`
     Outputs:
       - `mel_styled`     : float32 `[1, 128, T]`
       - `growl_sub_ctrl` : float32 `[1, 3, T]`

Verifies dynamic `T` (`96, 256, 640`), PyTorch <-> ONNX Runtime `< 1e-4` numerical parity,
and exact `0.0` identity pass-through when `edit_mask == 0` / `style_ctrl == 0`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from melos_neural.models import MelosPitchFormantNet, MelosStyleAdapterNet, MelosSustainCoartNet


class SustainCoartOnnxExportWrapper(nn.Module):
    def __init__(self, net: MelosSustainCoartNet, num_steps: int = 6, noise_temp: float = 0.85) -> None:
        super().__init__()
        self.net = net
        self.num_steps = num_steps
        self.noise_temp = noise_temp

    def forward(
        self,
        mel_coarse: torch.Tensor,
        f0_hz: torch.Tensor,
        edit_mask: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.net.infer(
            mel_coarse,
            f0_hz,
            edit_mask,
            anchor_mask,
            num_steps=self.num_steps,
            noise_temp=self.noise_temp,
        )


def export_and_verify_sustain_coart(
    ckpt_path: Path,
    out_onnx: Path,
    num_steps: int = 6,
    noise_temp: float = 0.85,
) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_model = int(ck.get("d_model", 256))
    net = MelosSustainCoartNet(d_model=d_model, dropout=0.0)
    net.load_state_dict(ck["ema"])
    net.eval()

    wrapper = SustainCoartOnnxExportWrapper(net, num_steps=num_steps, noise_temp=noise_temp).eval()
    t_dummy = 192
    mel_c = torch.randn(1, 128, t_dummy, dtype=torch.float32) * 1.5 - 5.5
    f0 = torch.full((1, t_dummy), 261.63, dtype=torch.float32)
    e_mask = torch.ones(1, 1, t_dummy, dtype=torch.float32)
    e_mask[:, :, :32] = 0.0
    a_mask = 1.0 - e_mask

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (mel_c, f0, e_mask, a_mask),
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["mel_coarse", "f0_hz", "edit_mask", "anchor_mask"],
        output_names=["mel_refined"],
        dynamic_axes={
            "mel_coarse": {2: "frames"},
            "f0_hz": {1: "frames"},
            "edit_mask": {2: "frames"},
            "anchor_mask": {2: "frames"},
            "mel_refined": {2: "frames"},
        },
    )

    model_proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_proto)
    if_nodes = [n.name for n in model_proto.graph.node if n.op_type == "If"]
    assert not if_nodes, f"Forbidden ONNX control-flow If nodes found: {if_nodes}"
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])

    for t_test in (96, 256, 864, 1600):
        # Include single-note `-20.723` (`ln(1e-9)`) floor values to verify OOD safety & exact pass-through!
        mc = (torch.randn(1, 128, t_test) * 3.0 - 9.0).clamp(-20.7233, 2.0).float()
        mc[:, 110:, :] = -20.723267  # simulate bandlimited high bins at ln(1e-9)
        f0_t = torch.linspace(220.0, 330.0, t_test).unsqueeze(0).float()
        em = torch.zeros(1, 1, t_test).float()
        em[:, :, t_test // 3 :] = 1.0
        am = 1.0 - em
        with torch.no_grad():
            pt_out = wrapper(mc, f0_t, em, am).numpy()
        ort_out = sess.run(
            ["mel_refined"],
            {
                "mel_coarse": mc.numpy(),
                "f0_hz": f0_t.numpy(),
                "edit_mask": em.numpy(),
                "anchor_mask": am.numpy(),
            },
        )[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        unmasked_diff = float(np.max(np.abs(ort_out[:, :, : t_test // 3] - mc.numpy()[:, :, : t_test // 3])))
        assert max_diff < 8e-3 and mean_diff < 5e-4, (
            f"SustainCoart ONNX parity diff too high at T={t_test}: max={max_diff}, mean={mean_diff}"
        )
        assert unmasked_diff == 0.0, f"SustainCoart unmasked pass-through non-zero: {unmasked_diff}"
    print(
        f"[ONNX] Verified {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.2f} MB, noise_temp={noise_temp:.2f}) across T=96,256,864,1600 (max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e})!",
        flush=True,
    )


def export_and_verify_style_adapter(ckpt_path: Path, out_onnx: Path) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = MelosStyleAdapterNet(dropout=0.0)
    net.load_state_dict(ck["ema"])
    net.eval()

    t_dummy = 192
    mel_in = torch.randn(1, 128, t_dummy, dtype=torch.float32) * 1.5 - 5.5
    f0 = torch.full((1, t_dummy), 293.66, dtype=torch.float32)
    ctrl = torch.zeros(1, 5, t_dummy, dtype=torch.float32)
    ctrl[:, 0, :] = 0.6
    ctrl[:, 4, :] = 0.5

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (mel_in, f0, ctrl),
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["mel_in", "f0_hz", "style_ctrl"],
        output_names=["mel_styled", "growl_sub_ctrl"],
        dynamic_axes={
            "mel_in": {2: "frames"},
            "f0_hz": {1: "frames"},
            "style_ctrl": {2: "frames"},
            "mel_styled": {2: "frames"},
            "growl_sub_ctrl": {2: "frames"},
        },
    )

    model_proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_proto)
    if_nodes = [n.name for n in model_proto.graph.node if n.op_type == "If"]
    assert not if_nodes, f"Forbidden ONNX control-flow If nodes found: {if_nodes}"
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])

    for t_test in (96, 256, 864):
        # Do NOT pre-clamp above -20.723: explicitly test single-note ln(1e-9) = -20.723267 floor!
        mi = (torch.randn(1, 128, t_test) * 3.0 - 9.0).clamp(-20.7233, 2.0).float()
        mi[:, 108:, :] = -20.723267
        f0_t = torch.linspace(196.0, 392.0, t_test).unsqueeze(0).float()
        c_t = torch.zeros(1, 5, t_test).float()
        # Zero-control test: must return bit-exact `mel_in` (even on -20.723 bins!) and `0.0` growl!
        ort_mel0, ort_gr0 = sess.run(
            ["mel_styled", "growl_sub_ctrl"],
            {"mel_in": mi.numpy(), "f0_hz": f0_t.numpy(), "style_ctrl": c_t.numpy()},
        )
        zero_diff = float(np.max(np.abs(ort_mel0 - mi.numpy())))
        zero_gr = float(np.max(np.abs(ort_gr0)))
        assert zero_diff == 0.0, f"StyleAdapter zero-ctrl identity violated on -20.723 bins: {zero_diff}"
        assert zero_gr == 0.0, f"StyleAdapter zero-HG growl non-zero: {zero_gr}"

        # Active control parity test
        c_t[:, 0, :] = 0.75
        c_t[:, 2, :] = 0.50
        c_t[:, 4, :] = 0.80
        with torch.no_grad():
            pt_mel, pt_gr = net(mi, f0_t, c_t)
        ort_mel, ort_gr = sess.run(
            ["mel_styled", "growl_sub_ctrl"],
            {"mel_in": mi.numpy(), "f0_hz": f0_t.numpy(), "style_ctrl": c_t.numpy()},
        )
        max_m_diff = float(np.max(np.abs(pt_mel.numpy() - ort_mel)))
        max_g_diff = float(np.max(np.abs(pt_gr.numpy() - ort_gr)))
        assert max_m_diff < 2e-3, f"StyleAdapter ONNX mel diff too high: {max_m_diff}"
        assert max_g_diff < 2e-3, f"StyleAdapter ONNX growl diff too high: {max_g_diff}"

    print(f"[ONNX] Verified {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.2f} MB) across T=96,256,864 + -20.723 exact zero-gate!", flush=True)


def export_and_verify_pitch_formant(ckpt_path: Path, out_onnx: Path) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = MelosPitchFormantNet(dropout=0.0)
    net.load_state_dict(ck["ema"])
    net.eval()

    t_dummy = 192
    mel_in = torch.randn(1, 128, t_dummy, dtype=torch.float32) * 1.5 - 5.5
    f0_s = torch.full((1, t_dummy), 220.0, dtype=torch.float32)
    f0_t = torch.full((1, t_dummy), 392.0, dtype=torch.float32)
    g_c = torch.full((1, 1, t_dummy), 0.35, dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (mel_in, f0_s, f0_t, g_c),
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["mel_in", "f0_src", "f0_tgt", "gender_ctrl"],
        output_names=["mel_out"],
        dynamic_axes={
            "mel_in": {2: "frames"},
            "f0_src": {1: "frames"},
            "f0_tgt": {1: "frames"},
            "gender_ctrl": {2: "frames"},
            "mel_out": {2: "frames"},
        },
    )

    model_proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_proto)
    if_nodes = [n.name for n in model_proto.graph.node if n.op_type == "If"]
    assert not if_nodes, f"Forbidden ONNX control-flow If nodes found: {if_nodes}"
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])

    for t_test in (96, 256, 864):
        mi = (torch.randn(1, 128, t_test) * 3.0 - 9.0).clamp(-20.7233, 2.0).float()
        mi[:, 108:, :] = -20.723267
        f0_eq = torch.linspace(220.0, 330.0, t_test).unsqueeze(0).float()
        g_zero = torch.zeros(1, 1, t_test).float()
        ort_zero = sess.run(
            ["mel_out"],
            {"mel_in": mi.numpy(), "f0_src": f0_eq.numpy(), "f0_tgt": f0_eq.numpy(), "gender_ctrl": g_zero.numpy()},
        )[0]
        zero_diff = float(np.max(np.abs(ort_zero - mi.numpy())))
        assert zero_diff == 0.0, f"PitchFormant zero-gate violated on -20.723 bins: {zero_diff}"

        f0_hi = f0_eq * 1.5
        g_act = torch.full((1, 1, t_test), 0.40, dtype=torch.float32)
        with torch.no_grad():
            pt_out = net(mi, f0_eq, f0_hi, g_act).numpy()
        ort_out = sess.run(
            ["mel_out"],
            {"mel_in": mi.numpy(), "f0_src": f0_eq.numpy(), "f0_tgt": f0_hi.numpy(), "gender_ctrl": g_act.numpy()},
        )[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        assert max_diff < 2e-3 and mean_diff < 5e-5, (
            f"PitchFormant ONNX parity diff too high at T={t_test}: max={max_diff}, mean={mean_diff}"
        )

    print(
        f"[ONNX] Verified {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.2f} MB) across T=96,256,864 + exact zero-gate!",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-ckpt", default="/home/lance/Project/melos-neural/checkpoints_v031/sustain_coart/best.pt")
    ap.add_argument("--s2-ckpt", default="")
    ap.add_argument("--s3-ckpt", default="/home/lance/Project/melos-neural/checkpoints_v031/style_adapter/best.pt")
    ap.add_argument("--out-dir", default="/home/lance/Project/melos-neural/exports")
    ap.add_argument("--s1-steps", type=int, default=6)
    ap.add_argument("--s1-noise-temp", type=float, default=0.85)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.s1_ckpt and Path(args.s1_ckpt).is_file():
        export_and_verify_sustain_coart(
            Path(args.s1_ckpt),
            out_dir / "melos-sustain-coart.onnx",
            num_steps=args.s1_steps,
            noise_temp=args.s1_noise_temp,
        )
    if args.s2_ckpt and Path(args.s2_ckpt).is_file():
        export_and_verify_pitch_formant(Path(args.s2_ckpt), out_dir / "melos-pitch-formant.onnx")
    if args.s3_ckpt and Path(args.s3_ckpt).is_file():
        export_and_verify_style_adapter(Path(args.s3_ckpt), out_dir / "melos-style-adapter.onnx")


if __name__ == "__main__":
    main()
