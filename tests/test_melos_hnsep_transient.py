"""Local CPU smoke tests for Route A (`MelosHnsepTransientNet`, Stage 0 DSP, Stage 1 step, Opset-17 ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from melos_neural.export_hnsep_onnx import (
    FORBIDDEN_ONNX_OPS,
    check_onnx_graph_invariants,
    export_and_verify_hnsep,
)
from melos_neural.hnsep_transient_model import (
    HNSEP_N_FFT,
    HNSEP_N_FREQ,
    MelosHnsepTransientNet,
    count_parameters,
    hnsep_masks_to_waveforms,
    waveform_to_hnsep_stft,
)
from melos_neural.preprocess_hnsep import (
    classify_phoneme,
    extract_hpss_transient_np,
    extract_sms_harmonic_np,
    pack_wav_int16,
    synthesize_fant_lf_harmonic_np,
    unpack_wav_int16,
)
from melos_neural.train_hnsep_transient import (
    InterHarmonicValleyLoss,
    MultiResComplexStftLoss,
    compute_routea_step_losses,
)


def test_model_architecture_forward_backward_and_invariants() -> None:
    net = MelosHnsepTransientNet(dropout=0.0)
    n_params = count_parameters(net)
    assert 1_800_000 <= n_params <= 3_200_000, f"Unexpected param count: {n_params}"

    # Verify arbitrary dynamic T >= 8 (no 32*hop divisibility required)
    net.eval()
    with torch.no_grad():
        for t_len in (8, 33, 86):
            x = torch.randn(1, 2, HNSEP_N_FREQ, t_len, dtype=torch.float32) * 0.3
            mh, mt, tg = net(x)
            assert mh.shape == (1, 2, HNSEP_N_FREQ, t_len)
            assert mt.shape == (1, 2, HNSEP_N_FREQ, t_len)
            assert tg.shape == (1, 1, t_len)
            assert torch.all(torch.isfinite(mh))
            assert torch.all(torch.isfinite(mt))
            assert torch.all(torch.isfinite(tg))
            assert float(tg.min()) >= 0.0 and float(tg.max()) <= 1.0

            # Simplex magnitude budget: |M_H| + |M_T| <= 1.0
            mag_sum = torch.sqrt(mh[:, 0] ** 2 + mh[:, 1] ** 2) + torch.sqrt(mt[:, 0] ** 2 + mt[:, 1] ** 2)
            assert float(mag_sum.max()) <= 1.0 + 1e-4

        # Silence safety check
        zeros = torch.zeros(1, 2, HNSEP_N_FREQ, 16, dtype=torch.float32)
        zh, zt, zg = net(zeros)
        assert torch.all(torch.isfinite(zh)) and torch.all(torch.isfinite(zt)) and torch.all(torch.isfinite(zg))

    # Scale invariance across -24 dB .. 0 dB loudness
    net.eval()
    x_ref = torch.randn(1, 2, HNSEP_N_FREQ, 24, dtype=torch.float32) * 0.4
    with torch.no_grad():
        mh1, mt1, tg1 = net(x_ref)
        mh2, mt2, tg2 = net(x_ref * 0.0625)  # -24 dB
    assert float(torch.max(torch.abs(mh1 - mh2))) < 2e-2
    assert float(torch.max(torch.abs(mt1 - mt2))) < 2e-2
    assert float(torch.max(torch.abs(tg1 - tg2))) < 2e-2

    # Backward gradient finiteness check across all trainable parameters
    net.train()
    x_tr = torch.randn(2, 2, HNSEP_N_FREQ, 16, dtype=torch.float32) * 0.3
    mh, mt, tg = net(x_tr)
    loss = mh.pow(2).mean() + mt.pow(2).mean() + tg.mean()
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient on {name}"


def test_onnx_opset17_export_zero_if_lstm_dynamic_t_and_conservation(tmp_path: Path) -> None:
    out_onnx = tmp_path / "melos-hnsep.onnx"
    res = export_and_verify_hnsep(
        ckpt_path=None,
        out_onnx=out_onnx,
        test_lengths=(8, 86, 565),
        run_benchmark=False,
    )
    assert out_onnx.is_file()
    info = check_onnx_graph_invariants(out_onnx)
    assert info["opset"] == 17
    for bad_op in FORBIDDEN_ONNX_OPS:
        assert bad_op not in info["op_counts"], f"Forbidden op {bad_op} present in ONNX graph"
    for t_len in (8, 86, 565):
        m = res["parity"][t_len]
        assert m["max_diff_h"] < 1e-3
        assert m["max_diff_t"] < 1e-3
        assert m["max_diff_g"] < 1e-3
        assert m["max_budget"] <= 1.0 + 1e-4
        assert m["conservation_err"] < 1e-5


def test_waveform_three_way_conservation_identity() -> None:
    rng = np.random.default_rng(123)
    wav_np, _ = synthesize_fant_lf_harmonic_np(44100, rng)
    wav = torch.from_numpy(wav_np).unsqueeze(0)
    window = torch.hann_window(HNSEP_N_FFT, periodic=True, dtype=torch.float32)

    net = MelosHnsepTransientNet(dropout=0.0).eval()
    with torch.no_grad():
        spec_ri = waveform_to_hnsep_stft(wav, window)
        mh, mt, _ = net(spec_ri)
        yh, yb, yt = hnsep_masks_to_waveforms(wav, spec_ri, mh, mt, window)

    recon = yh + yb + yt
    err = float(torch.max(torch.abs(recon - wav)).item())
    assert err < 1e-6, f"Exact conservation violated: max_err={err}"


def test_stage0_apache2_dsp_physics_helpers() -> None:
    rng = np.random.default_rng(42)
    # 1. SMS harmonic separation on synthetic Fant-LF harmonic + white breath noise
    y_harm_true, f0_true = synthesize_fant_lf_harmonic_np(22050, rng)
    breath_noise = rng.standard_normal(22050).astype(np.float32) * 0.03
    y_mix = y_harm_true + breath_noise
    y_harm_est, y_res_est = extract_sms_harmonic_np(y_mix, f0_true)
    assert float(np.max(np.abs((y_harm_est + y_res_est) - y_mix))) < 1e-5
    # SMS should recover harmonic energy cleanly and push noise out to y_res
    corr = float(np.corrcoef(y_harm_true, y_harm_est)[0, 1])
    assert corr > 0.85, f"SMS harmonic correlation too low: {corr}"

    # 2. 1.45 ms HPSS plosive transient isolation on a 2 ms broadband burst embedded in steady vowel
    burst = np.zeros(8192, dtype=np.float32)
    t_b = np.arange(120, dtype=np.float32)
    burst[4000:4120] = (rng.standard_normal(120).astype(np.float32) * np.exp(-t_b / 25.0)) * 0.6
    steady = y_harm_true[:8192] * 0.3
    y_tr, y_st = extract_hpss_transient_np(steady + burst)
    assert float(np.max(np.abs((y_tr + y_st) - (steady + burst)))) < 1e-5
    peak_in_burst = float(np.max(np.abs(y_tr[3950:4200])))
    peak_outside = float(np.max(np.abs(y_tr[:3500])))
    assert peak_in_burst > peak_outside * 2.5, (
        f"HPSS failed to isolate burst: in={peak_in_burst}, out={peak_outside}"
    )

    # 3. 9-language phoneme taxonomy
    assert classify_phoneme("p") == "plosive"
    assert classify_phoneme("P") == "plosive"
    assert classify_phoneme("tː") == "plosive"
    assert classify_phoneme("t̪") == "plosive"
    assert classify_phoneme("kʰ") == "plosive"
    assert classify_phoneme("tɕ") == "plosive"
    assert classify_phoneme("CH") == "plosive"
    assert classify_phoneme("<AP>") == "breath"
    assert classify_phoneme("AP") == "breath"
    assert classify_phoneme("sʰ") == "fricative"
    assert classify_phoneme("SH") == "fricative"
    assert classify_phoneme("AH0") == "voiced"

    # 4. Compact int16 pack/unpack fidelity
    q, sc = pack_wav_int16(y_harm_true)
    rec = unpack_wav_int16(q, sc)
    assert float(np.max(np.abs(rec - y_harm_true))) < 1e-4


def test_stage1_training_step_smoke_cpu() -> None:
    rng = np.random.default_rng(77)
    L = 16384  # ~0.37s -> T = 33 frames
    T = L // 512 + 1

    # Build a 2-sample batch: sample 0 = remix, sample 1 = real
    yh0, f0_0 = synthesize_fant_lf_harmonic_np(L, rng)
    yb0 = rng.standard_normal(L).astype(np.float32) * 0.02
    yt0 = np.zeros(L, dtype=np.float32)
    yt0[4000:4120] = rng.standard_normal(120).astype(np.float32) * 0.25
    mix0 = yh0 + yb0 + yt0
    tg0 = np.zeros(T, dtype=np.float32)
    tg0[7:10] = 1.0

    mix1, f0_1 = synthesize_fant_lf_harmonic_np(L, rng)
    mix1 = mix1 + rng.standard_normal(L).astype(np.float32) * 0.015
    pm1 = np.zeros(T, dtype=np.float32)
    vm1 = (f0_1 >= 60.0).astype(np.float32)

    batch = (
        torch.from_numpy(np.stack([mix0, mix1])),
        torch.from_numpy(np.stack([yh0, np.zeros(L, dtype=np.float32)])),
        torch.from_numpy(np.stack([yb0, np.zeros(L, dtype=np.float32)])),
        torch.from_numpy(np.stack([yt0, np.zeros(L, dtype=np.float32)])),
        torch.from_numpy(np.stack([tg0, np.zeros(T, dtype=np.float32)])),
        torch.from_numpy(np.stack([f0_0, f0_1])),
        torch.tensor([0.0, 1.0], dtype=torch.float32),
        torch.from_numpy(np.stack([tg0, pm1])),
        torch.from_numpy(np.stack([vm1 * (1.0 - tg0), vm1])),
    )

    model = MelosHnsepTransientNet(dropout=0.04)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    window = torch.hann_window(HNSEP_N_FFT, periodic=True, dtype=torch.float32)
    stft_loss = MultiResComplexStftLoss()
    valley_loss = InterHarmonicValleyLoss()

    opt.zero_grad(set_to_none=True)
    loss, stats = compute_routea_step_losses(
        model, batch, window, stft_loss, valley_loss, None, use_amp=False, run_vocoder_hb=False
    )
    assert torch.isfinite(loss), f"Non-finite training step loss: {loss}"
    assert "l_harm" in stats and "l_breath" in stats and "l_trans" in stats and "l_real_val" in stats
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    for name, p in model.named_parameters():
        assert torch.all(torch.isfinite(p)), f"Parameter {name} became non-finite after step"

    # Regression test: zero-target stem (clean_harm / unvoiced regime) must NOT explode STFT loss
    silent_tgt = torch.zeros_like(batch[0][:1])
    nonzero_pred = batch[0][:1] * 0.5
    zero_stem_loss = stft_loss(nonzero_pred, silent_tgt, ref_wav=batch[0][:1])
    assert torch.isfinite(zero_stem_loss) and float(zero_stem_loss.item()) < 15.0, (
        f"Silent-stem STFT loss exploded: {float(zero_stem_loss.item())}"
    )
