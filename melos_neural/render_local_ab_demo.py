"""End-to-End Real-UST & Real-`oto.ini` A/B Audition Renderer (`v0.2.2` vs `v0.3.1` Rust DirectML).

Drives the compiled `rust/target/release/{melos-server.exe, melos.exe, melos-wavtool.exe}` directly
on real musical `.ust` scores (with read-only mirrored voicebank caches via `render_ust.py`'s
`Voicebank` & `build_song_timeline` engine):
1. Japanese VCV (`紅鏡緋色edge`):
   - `Melos_Legato_Cantabile.ust` (`v0.2.2` mechanical vs `v0.3.1` neural coarticulation)
   - `Claudia_Chorus.ust` (`v0.2.2` vs `v0.3.1` + `Ht+75`, `Ht-75`, `Ho+75`, `Hr+75`, `HG+80` growl)
   - `JA_5s_Sustained_C4_Vibrato.ust` (`v0.2.2` ping-pong vs `v0.2.2` linear stretch vs `v0.3.1` 6-step Bridge Flow)
2. Chinese CVVC (`五世百米 新CVVChinese 1.0`):
   - `ZH_DaYu_Phrase.ust` (《大鱼》 real CVVC lyrics/consonants/legato: `v0.2.2` vs `v0.3.1` + 5D style & `HG+80` growl)
   - `ZH_5s_Sustained_C4_Vibrato.ust` (`v0.2.2` ping-pong vs `v0.2.2` linear stretch vs `v0.3.1` 6-step Bridge Flow)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf


def _load_ust_renderer_module():
    script_path = Path(r"C:\Users\19765\.gemini\config\skills\ust-wav-renderer\scripts\render_ust.py")
    spec = importlib.util.spec_from_file_location("ust_renderer_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ust_renderer_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _wait_server_ready(port: int, proc: subprocess.Popen, timeout_sec: float = 35.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"melos-server exited prematurely with code {proc.returncode}")
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/stats",
                headers={"X-Melos-Client": "1"},
            )
            with opener.open(req, timeout=1.5) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("ready"):
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"melos-server on port {port} did not become ready within {timeout_sec}s")


def _fetch_server_stats(port: int) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/stats",
        headers={"X-Melos-Client": "1"},
    )
    with opener.open(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ManagedMelosServer:
    def __init__(
        self,
        engine_root: Path,
        work_dir: Path,
        port: int,
        loop_mode: bool,
        neural_sustain: bool,
        neural_style: bool,
        neural_pitch_formant: bool = True,
    ) -> None:
        self.engine_root = engine_root
        self.work_dir = work_dir
        self.port = port
        self.cfg_path = work_dir / f"melos_srv_{port}.yaml"
        self.log_out = work_dir / f"melos_srv_{port}.out.log"
        self.log_err = work_dir / f"melos_srv_{port}.err.log"
        self.proc: subprocess.Popen | None = None

        er = engine_root.as_posix()
        yaml_txt = (
            f"port: {port}\n"
            f"vocoder_path: {er}/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.onnx\n"
            f"hnsep_model_path: {er}/hnsep/vr/model.onnx\n"
            f"sustain_coart_path: {er}/neural/melos-sustain-coart.onnx\n"
            f"pitch_formant_path: {er}/neural/melos-pitch-formant.onnx\n"
            f"style_adapter_path: {er}/neural/melos-style-adapter.onnx\n"
            f"loop_mode: {'true' if loop_mode else 'false'}\n"
            f"neural_sustain_coart: {'true' if neural_sustain else 'false'}\n"
            f"neural_pitch_formant: {'true' if neural_pitch_formant else 'false'}\n"
            f"neural_style_adapter: {'true' if neural_style else 'false'}\n"
            f"device: auto\n"
            f"neural_device: auto\n"
            f"max_workers: 2\n"
        )
        self.cfg_path.write_bytes(yaml_txt.encode("utf-8"))

    def __enter__(self) -> "ManagedMelosServer":
        srv_exe = self.engine_root / "rust" / "target" / "release" / "melos-server.exe"
        f_out = open(self.log_out, "wb")
        f_err = open(self.log_err, "wb")
        self._files = (f_out, f_err)
        self.proc = subprocess.Popen(
            [str(srv_exe), "--config", str(self.cfg_path), "--port", str(self.port)],
            cwd=str(self.engine_root),
            stdout=f_out,
            stderr=f_err,
        )
        _wait_server_ready(self.port, self.proc)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for f in getattr(self, "_files", ()):
            f.close()


def _write_single_long_note_ust(
    path: Path,
    lyric: str,
    midi_num: int = 60,
    dur_ticks: int = 9120,
    with_vibrato: bool = False,
    extra_flags: str = "",
) -> None:
    """Create an extreme 9.5-second (`9120` ticks @ 120 BPM) sustained single-note Mode2 `.ust`."""
    vbr_line = "VBR=55,180,34,22,18,0,0,0\n" if with_vibrato else ""
    flag_line = f"Flags={extra_flags}\n" if extra_flags else ""
    pbs_lines = "PBS=-25;0\nPBW=55\nPBY=0\n" if with_vibrato else ""
    txt = (
        "[#VERSION]\nUST Version1.2\n"
        "[#SETTING]\nTempo=120.00\nTracks=1\nMode2=True\n"
        "[#0000]\nLength=120\nLyric=R\nNoteNum=60\n"
        f"[#0001]\nLength={dur_ticks}\nLyric={lyric}\nNoteNum={midi_num}\n"
        "Velocity=100\nIntensity=100\nModulation=0\n"
        f"{flag_line}{pbs_lines}{vbr_line}"
        "Envelope=0,15,35,0,100,100,0\n"
        "[#0002]\nLength=120\nLyric=R\nNoteNum=60\n"
        "[#TRACKEND]\n"
    )
    path.write_bytes(txt.encode("utf-8"))


def _clone_ust_with_flags(src_ust: Path, dst_ust: Path, extra_flag: str, max_sung_notes: int = 10) -> None:
    """Copy a real `.ust` ( optionally keeping first `max_sung_notes` notes ) and apply `Flags` cleanly."""
    raw = src_ust.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp932", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("cp932", errors="replace")

    sections: List[List[str]] = []
    cur: List[str] = []
    for line in text.splitlines():
        if line.strip().startswith("[#") and line.strip().endswith("]") and cur:
            sections.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append(cur)

    out_lines: List[str] = []
    sung_seen = 0
    for sec in sections:
        hdr = sec[0].strip()
        if hdr in ("[#VERSION]", "[#SETTING]"):
            out_lines.extend(sec)
            continue
        if hdr == "[#TRACKEND]":
            break
        is_rest = any(l.strip() in ("Lyric=R", "Lyric=") for l in sec)
        if not is_rest:
            if sung_seen >= max_sung_notes:
                break
            sung_seen += 1
            new_sec = [l for l in sec if not l.strip().startswith("Flags=")]
            new_sec.append(f"Flags={extra_flag}")
            out_lines.extend(new_sec)
        else:
            if sung_seen >= max_sung_notes:
                break
            out_lines.extend(sec)

    out_lines.extend(["[#9999]", "Length=120", "Lyric=R", "NoteNum=60", "[#TRACKEND]"])
    dst_ust.write_bytes(("\n".join(out_lines) + "\n").encode("utf-8"))


def _render_ust_on_melos_port(
    ust_mod,
    ust_path: Path,
    vb_dir: Path,
    vb_cache_dir: Path,
    engine_root: Path,
    port: int,
    out_wav: Path,
    work_dir: Path,
) -> dict:
    tempo, _settings, items = ust_mod.parse_ust(ust_path)
    vb = ust_mod.Voicebank(vb_dir, vb_cache_dir)
    steps, _vcv_mids = ust_mod.build_song_timeline(tempo, items, vb)

    melos_exe = engine_root / "rust" / "target" / "release" / "melos.exe"
    wavtool_exe = engine_root / "rust" / "target" / "release" / "melos-wavtool.exe"

    env = os.environ.copy()
    env["MELOS_PORT"] = str(port)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    # Monkey-patch ust_mod.fetch_json to bypass system WinINET/HTTP proxy and send X-Melos-Client header
    def _direct_fetch_json(_url: str) -> dict:
        return _fetch_server_stats(port)

    ust_mod.fetch_json = _direct_fetch_json
    wav, info = ust_mod.render_melos(
        steps,
        tempo,
        melos_exe,
        wavtool_exe,
        work_dir,
        out_wav,
        port,
        env,
    )
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if len(wav) else 0.0
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    info["rms"] = round(rms, 4)
    info["peak"] = round(peak, 4)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-root", default=r"C:\Project\hifi", type=Path)
    ap.add_argument(
        "--out-dir",
        default=r"C:\Users\19765\.gemini\antigravity\brain\6b4fa8cd-ba7e-4b33-bfcc-985c4c845b19\ab_audition_v031",
        type=Path,
    )
    args = ap.parse_args()

    ust_mod = _load_ust_renderer_module()
    engine_root = args.engine_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ja_vb = Path(r"C:\Users\19765\Documents\OpenUtau\Singers\紅鏡緋色edge")
    zh_vb = Path(r"C:\Users\19765\Documents\OpenUtau\Singers\五世百米 新CVVChinese 1.0")

    ja_legato_ust = Path(r"C:\Project\hifi\TestResults\melos_ab_demo\Melos_Legato_Cantabile.ust")
    ja_claudia_ust = Path(r"C:\Project\hifi\TestResults\melos_v021_stems\usts\Claudia_Chorus.ust")
    zh_dayu_ust = Path(r"C:\Users\19765\.gemini\antigravity\brain\f46fd1fd-2477-4d51-9693-cf5dff79ddc9\scratch\prev_ZH_Vibrato_DaYu_cvvc.ust")

    beacon_path = Path.home() / ".melos" / "server.json"
    saved_beacon = beacon_path.read_bytes() if beacon_path.is_file() else None
    tmp_root = Path(tempfile.mkdtemp(prefix="melos_v031_ab_"))
    try:
        # 9.5s (9120 ticks @ 120 BPM) Extreme Straight-Tone & Late-Vibrato Sustains
        ja_long_straight_ust = tmp_root / "JA_Long9p5s_Straight.ust"
        zh_long_straight_ust = tmp_root / "ZH_Long9p5s_Straight.ust"
        ja_long_vib_ust = tmp_root / "JA_Long9p5s_Vibrato.ust"
        zh_long_vib_ust = tmp_root / "ZH_Long9p5s_Vibrato.ust"
        _write_single_long_note_ust(ja_long_straight_ust, "- あ", midi_num=64, dur_ticks=9120, with_vibrato=False)
        _write_single_long_note_ust(zh_long_straight_ust, "a", midi_num=60, dur_ticks=9120, with_vibrato=False)
        _write_single_long_note_ust(ja_long_vib_ust, "- あ", midi_num=64, dur_ticks=9120, with_vibrato=True)
        _write_single_long_note_ust(zh_long_vib_ust, "a", midi_num=60, dur_ticks=9120, with_vibrato=True)

        zh_dayu_short = tmp_root / "ZH_DaYu_FullClause.ust"
        _clone_ust_with_flags(zh_dayu_ust, zh_dayu_short, "", max_sung_notes=25)
        ja_claudia_short = tmp_root / "JA_Claudia_FullClause.ust"
        _clone_ust_with_flags(ja_claudia_ust, ja_claudia_short, "", max_sung_notes=16)

        vb_cache_ja_v022 = tmp_root / "vb_ja_v022"
        vb_cache_zh_v022 = tmp_root / "vb_zh_v022"
        vb_cache_ja_v031 = tmp_root / "vb_ja_v031"
        vb_cache_zh_v031 = tmp_root / "vb_zh_v031"

        report: Dict[str, dict] = {}

        # 1. v0.2.2 Ping-Pong Loop Baseline (9.5s extreme straight & vibrato sustain)
        p_pp = ust_mod.pick_free_port()
        with ManagedMelosServer(engine_root, tmp_root, p_pp, loop_mode=True, neural_sustain=False, neural_style=False, neural_pitch_formant=False):
            report["ja_1a_long9p5s_straight_v022_pingpong"] = _render_ust_on_melos_port(
                ust_mod, ja_long_straight_ust, ja_vb, vb_cache_ja_v022, engine_root, p_pp,
                out_dir / "ja_benikagami" / "1a_long9p5s_straight_v022_pingpong.wav", tmp_root / "w_ja_pp_s"
            )
            report["zh_1a_long9p5s_straight_v022_pingpong"] = _render_ust_on_melos_port(
                ust_mod, zh_long_straight_ust, zh_vb, vb_cache_zh_v022, engine_root, p_pp,
                out_dir / "zh_wushibaimi" / "1a_long9p5s_straight_v022_pingpong.wav", tmp_root / "w_zh_pp_s"
            )
            report["ja_1b_long9p5s_vibrato_v022_pingpong"] = _render_ust_on_melos_port(
                ust_mod, ja_long_vib_ust, ja_vb, vb_cache_ja_v022, engine_root, p_pp,
                out_dir / "ja_benikagami" / "1b_long9p5s_vibrato_v022_pingpong.wav", tmp_root / "w_ja_pp_v"
            )
            report["zh_1b_long9p5s_vibrato_v022_pingpong"] = _render_ust_on_melos_port(
                ust_mod, zh_long_vib_ust, zh_vb, vb_cache_zh_v022, engine_root, p_pp,
                out_dir / "zh_wushibaimi" / "1b_long9p5s_vibrato_v022_pingpong.wav", tmp_root / "w_zh_pp_v"
            )

        # 2. v0.2.2 Linear Stretch, Mechanical Phrase Crossfade & Mechanical g/Pitch-Shift Baseline
        p_v022 = ust_mod.pick_free_port()
        with ManagedMelosServer(engine_root, tmp_root, p_v022, loop_mode=False, neural_sustain=False, neural_style=False, neural_pitch_formant=False):
            report["ja_1a_long9p5s_straight_v022_stretch"] = _render_ust_on_melos_port(
                ust_mod, ja_long_straight_ust, ja_vb, vb_cache_ja_v022, engine_root, p_v022,
                out_dir / "ja_benikagami" / "1a_long9p5s_straight_v022_linear_stretch.wav", tmp_root / "w_ja_str_s"
            )
            report["zh_1a_long9p5s_straight_v022_stretch"] = _render_ust_on_melos_port(
                ust_mod, zh_long_straight_ust, zh_vb, vb_cache_zh_v022, engine_root, p_v022,
                out_dir / "zh_wushibaimi" / "1a_long9p5s_straight_v022_linear_stretch.wav", tmp_root / "w_zh_str_s"
            )
            report["ja_1b_long9p5s_vibrato_v022_stretch"] = _render_ust_on_melos_port(
                ust_mod, ja_long_vib_ust, ja_vb, vb_cache_ja_v022, engine_root, p_v022,
                out_dir / "ja_benikagami" / "1b_long9p5s_vibrato_v022_linear_stretch.wav", tmp_root / "w_ja_str_v"
            )
            report["zh_1b_long9p5s_vibrato_v022_stretch"] = _render_ust_on_melos_port(
                ust_mod, zh_long_vib_ust, zh_vb, vb_cache_zh_v022, engine_root, p_v022,
                out_dir / "zh_wushibaimi" / "1b_long9p5s_vibrato_v022_linear_stretch.wav", tmp_root / "w_zh_str_v"
            )
            report["ja_2_legato_cantabile_v022"] = _render_ust_on_melos_port(
                ust_mod, ja_legato_ust, ja_vb, vb_cache_ja_v022, engine_root, p_v022,
                out_dir / "ja_benikagami" / "2_Melos_Legato_Cantabile_v022_mech.wav", tmp_root / "w_ja_leg0"
            )
            report["ja_2_claudia_chorus_v022"] = _render_ust_on_melos_port(
                ust_mod, ja_claudia_short, ja_vb, vb_cache_ja_v022, engine_root, p_v022,
                out_dir / "ja_benikagami" / "2_Claudia_Chorus_v022_mech.wav", tmp_root / "w_ja_cl0"
            )
            report["zh_2_dayu_phrase_v022"] = _render_ust_on_melos_port(
                ust_mod, zh_dayu_short, zh_vb, vb_cache_zh_v022, engine_root, p_v022,
                out_dir / "zh_wushibaimi" / "2_DaYu_CVVC_Phrase_v022_mech.wav", tmp_root / "w_zh_dy0"
            )
            # Mechanical g+35 / g-35 / +12st octave-up baselines for Scheme 2 A/B
            for pf_tag, pf_flag in (("4_pf_1_g_pos35", "g35"), ("4_pf_2_g_neg35", "g-35"), ("4_pf_3_pitch_up12st", "t120")):
                ja_pf_u = tmp_root / f"ja_{pf_tag}.ust"
                zh_pf_u = tmp_root / f"zh_{pf_tag}.ust"
                _clone_ust_with_flags(ja_claudia_ust, ja_pf_u, pf_flag, max_sung_notes=6)
                _clone_ust_with_flags(zh_dayu_ust, zh_pf_u, pf_flag, max_sung_notes=13)
                report[f"ja_{pf_tag}_v022_mech"] = _render_ust_on_melos_port(
                    ust_mod, ja_pf_u, ja_vb, vb_cache_ja_v022, engine_root, p_v022,
                    out_dir / "ja_benikagami" / f"{pf_tag}_v022_mech.wav", tmp_root / f"w_ja_{pf_tag}_0"
                )
                report[f"zh_{pf_tag}_v022_mech"] = _render_ust_on_melos_port(
                    ust_mod, zh_pf_u, zh_vb, vb_cache_zh_v022, engine_root, p_v022,
                    out_dir / "zh_wushibaimi" / f"{pf_tag}_v022_mech.wav", tmp_root / f"w_zh_{pf_tag}_0"
                )

        # 3. v0.4.0 Full Neural Engine (PitchFormant + SustainCoart ModGAN + StyleAdapter + Physiological Vitality)
        p_v031 = ust_mod.pick_free_port()
        with ManagedMelosServer(engine_root, tmp_root, p_v031, loop_mode=False, neural_sustain=True, neural_style=True, neural_pitch_formant=True):
            report["ja_1a_long9p5s_straight_v031_neural"] = _render_ust_on_melos_port(
                ust_mod, ja_long_straight_ust, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                out_dir / "ja_benikagami" / "1a_long9p5s_straight_v031_neural.wav", tmp_root / "w_ja_n1_s"
            )
            report["zh_1a_long9p5s_straight_v031_neural"] = _render_ust_on_melos_port(
                ust_mod, zh_long_straight_ust, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                out_dir / "zh_wushibaimi" / "1a_long9p5s_straight_v031_neural.wav", tmp_root / "w_zh_n1_s"
            )
            report["ja_1b_long9p5s_vibrato_v031_neural"] = _render_ust_on_melos_port(
                ust_mod, ja_long_vib_ust, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                out_dir / "ja_benikagami" / "1b_long9p5s_vibrato_v031_neural.wav", tmp_root / "w_ja_n1_v"
            )
            report["zh_1b_long9p5s_vibrato_v031_neural"] = _render_ust_on_melos_port(
                ust_mod, zh_long_vib_ust, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                out_dir / "zh_wushibaimi" / "1b_long9p5s_vibrato_v031_neural.wav", tmp_root / "w_zh_n1_v"
            )
            # 13.25s (>1024 frames) cross-chunk + Ht75 style-retention stress test
            ja_13s_ht_ust = tmp_root / "JA_Long13s_CrossChunk_Ht75.ust"
            zh_13s_ht_ust = tmp_root / "ZH_Long13s_CrossChunk_Ht75.ust"
            _write_single_long_note_ust(ja_13s_ht_ust, "- あ", midi_num=64, dur_ticks=12480, with_vibrato=False, extra_flags="Ht75")
            _write_single_long_note_ust(zh_13s_ht_ust, "a", midi_num=60, dur_ticks=12480, with_vibrato=False, extra_flags="Ht75")
            report["ja_1c_long13s_crosschunk_Ht75_v031"] = _render_ust_on_melos_port(
                ust_mod, ja_13s_ht_ust, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                out_dir / "ja_benikagami" / "1c_long13s_crosschunk_Ht75_v031_neural.wav", tmp_root / "w_ja_13s"
            )
            report["zh_1c_long13s_crosschunk_Ht75_v031"] = _render_ust_on_melos_port(
                ust_mod, zh_13s_ht_ust, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                out_dir / "zh_wushibaimi" / "1c_long13s_crosschunk_Ht75_v031_neural.wav", tmp_root / "w_zh_13s"
            )
            report["ja_2_legato_cantabile_v031"] = _render_ust_on_melos_port(
                ust_mod, ja_legato_ust, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                out_dir / "ja_benikagami" / "2_Melos_Legato_Cantabile_v031_neural.wav", tmp_root / "w_ja_leg1"
            )
            report["ja_2_claudia_chorus_v031"] = _render_ust_on_melos_port(
                ust_mod, ja_claudia_short, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                out_dir / "ja_benikagami" / "2_Claudia_Chorus_v031_neural.wav", tmp_root / "w_ja_cl1"
            )
            report["zh_2_dayu_phrase_v031"] = _render_ust_on_melos_port(
                ust_mod, zh_dayu_short, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                out_dir / "zh_wushibaimi" / "2_DaYu_CVVC_Phrase_v031_neural.wav", tmp_root / "w_zh_dy1"
            )

            style_cases = [
                ("3_style_0_neutral", ""),
                ("3_style_1_Ht_pos75_bright_belt", "Ht75"),
                ("3_style_2_Ht_neg75_soft_falsetto", "Ht-75"),
                ("3_style_3_Ho_pos75_open_mouth", "Ho75"),
                ("3_style_4_Hr_pos75_pharyngeal_ring", "Hr75"),
                ("3_style_5_HG_pos80_supraglottic_growl", "Ht30Hr35HG80"),
            ]
            for s_name, flag_str in style_cases:
                ja_st_ust = tmp_root / f"ja_{s_name}.ust"
                zh_st_ust = tmp_root / f"zh_{s_name}.ust"
                _clone_ust_with_flags(ja_claudia_ust, ja_st_ust, flag_str, max_sung_notes=5)
                _clone_ust_with_flags(zh_dayu_ust, zh_st_ust, flag_str, max_sung_notes=13)

                report[f"ja_{s_name}"] = _render_ust_on_melos_port(
                    ust_mod, ja_st_ust, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                    out_dir / "ja_benikagami" / f"{s_name}.wav", tmp_root / f"w_ja_{s_name}"
                )
                report[f"zh_{s_name}"] = _render_ust_on_melos_port(
                    ust_mod, zh_st_ust, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                    out_dir / "zh_wushibaimi" / f"{s_name}.wav", tmp_root / f"w_zh_{s_name}"
                )

            # Scheme 2 Neural PitchFormant A/B (`g+35`, `g-35`, `+12st` octave-up)
            for pf_tag, pf_flag in (("4_pf_1_g_pos35", "g35"), ("4_pf_2_g_neg35", "g-35"), ("4_pf_3_pitch_up12st", "t120")):
                ja_pf_u = tmp_root / f"ja_{pf_tag}.ust"
                zh_pf_u = tmp_root / f"zh_{pf_tag}.ust"
                report[f"ja_{pf_tag}_v040_neural"] = _render_ust_on_melos_port(
                    ust_mod, ja_pf_u, ja_vb, vb_cache_ja_v031, engine_root, p_v031,
                    out_dir / "ja_benikagami" / f"{pf_tag}_v040_neural.wav", tmp_root / f"w_ja_{pf_tag}_1"
                )
                report[f"zh_{pf_tag}_v040_neural"] = _render_ust_on_melos_port(
                    ust_mod, zh_pf_u, zh_vb, vb_cache_zh_v031, engine_root, p_v031,
                    out_dir / "zh_wushibaimi" / f"{pf_tag}_v040_neural.wav", tmp_root / f"w_zh_{pf_tag}_1"
                )

        (out_dir / "ab_render_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[AB-UST-Demo] Successfully rendered {len(report)} real-UST audition WAVs into {out_dir}")
    finally:
        if saved_beacon is not None:
            tmp_b = beacon_path.with_suffix(".json.tmp")
            tmp_b.write_bytes(saved_beacon)
            os.replace(tmp_b, beacon_path)
        elif beacon_path.is_file():
            beacon_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
