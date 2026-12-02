import contextlib
import logging
import time
import numpy as np
import torch
import scipy.interpolate as interp
from pathlib import Path

from config import CONFIG
from backend import models
from util.growl import growl
from util.vocal_fry import apply_lf_vocal_fry, prepare_vocal_fry_excitation
from util.audio import (
    _peak_abs,
    couple_aperiodic_to_tension,
    dynamic_range_compression_torch,
    loudness_norm,
    pre_emphasis_base_tension,
    read_wav,
    save_wav,
)
from util.parse_utau import flag_re, midi_to_hz, note_to_midi, pitch_string_to_cents
from util.cache_manager import cache_manager
from util.onnx_dsp import dynamic_range_compression_np
from backend.stats import ResampleStats, stats_collector

cache_ext = '.hifi.bin'  # bare binary feature cache extension (falls back to legacy .hifi.npz)


def _gpu_lock(use_gpu: bool):
    return models.gpu_infer_lock if use_gpu else contextlib.nullcontext()


class Resampler:
    def __init__(self, in_file, out_file, pitch, velocity, flags='', offset=0, length=1000, consonant=0, cutoff=0, volume=100, modulation=0, tempo='!100', pitch_string='AA', *, auto_render: bool = True):
        self.in_file = Path(in_file)
        self.out_file = out_file
        self.pitch = note_to_midi(pitch)
        self.velocity = float(velocity)
        self.flags = {}
        for k, v in flag_re.findall(flags.replace('/', '')):
            if k not in self.flags:
                self.flags[k] = int(v) if v else None
        self.offset = float(offset)
        self.length = max(1, int(round(float(length))))
        self.consonant = float(consonant)
        self.cutoff = float(cutoff)
        self.volume = float(volume)
        self.modulation = float(modulation)
        parsed_tempo = float(tempo[1:]) if str(tempo).startswith('!') else float(tempo)
        self.tempo = max(1.0, parsed_tempo)
        self.pitchbend = pitch_string_to_cents(pitch_string)
        self._feature_cache_hit = False
        self._hnsep_cache_hit = False
        self._input_samples = 0
        self._output_samples = 0
        self._synthesis_ms = 0.0
        self._postprocess_ms = 0.0

        if auto_render:
            self.render()

    def render(self):
        t0 = time.perf_counter()
        self._feature_cache_hit = False
        self._hnsep_cache_hit = False
        self._input_samples = 0
        self._output_samples = 0
        self._synthesis_ms = 0.0
        self._postprocess_ms = 0.0

        t_feat0 = time.perf_counter()
        features = self.get_features()
        feature_ms = (time.perf_counter() - t_feat0) * 1000.0

        self.resample(features)
        total_ms = (time.perf_counter() - t0) * 1000.0
        is_null_output = str(self.out_file).strip().lower() in ('nul', '/dev/null')
        if not is_null_output:
            stats_collector.record(
                ResampleStats(
                    note_name=self.in_file.stem,
                    feature_ms=feature_ms,
                    synthesis_ms=self._synthesis_ms,
                    postprocess_ms=self._postprocess_ms,
                    total_ms=total_ms,
                    cache_hit=self._feature_cache_hit,
                    hnsep_cache_hit=self._hnsep_cache_hit,
                    input_samples=self._input_samples,
                    output_samples=self._output_samples,
                    success=True,
                )
            )
        logging.info(f"Render finished in {total_ms:.1f} ms: {self.in_file.name} -> {Path(self.out_file).name}")

    def get_features(self):
        features_path = self.in_file.with_suffix(cache_ext)

        hb_val = self.flags.get('Hb', 100)
        hv_val = self.flags.get('Hv', 100)
        ht_val = self.flags.get('Ht', 0)
        ho_val = self.flags.get('Ho', 0)
        hr_val = self.flags.get('Hr', 0)
        g_val = self.flags.get('g', 0)
        self.flags['Hb'] = int(np.clip(100 if hb_val is None else hb_val, 0, 500))
        self.flags['Hv'] = int(np.clip(100 if hv_val is None else hv_val, 0, 150))
        self.flags['Ht'] = int(np.clip(0 if ht_val is None else ht_val, -100, 100))
        self.flags['Ho'] = int(np.clip(0 if ho_val is None else ho_val, -100, 100))
        self.flags['Hr'] = int(np.clip(0 if hr_val is None else hr_val, -100, 100))
        self.flags['g'] = int(np.clip(0 if g_val is None else g_val, -100, 100))

        flag_suffix = '_'.join(
            f"{k}{v}v3" if (k == 'Ht' and v) else f"{k}{v if v is not None else ''}"
            for k, v in sorted(self.flags.items())
            if k in ['Hb', 'Hv', 'Ht', 'g'] or (k in ['Ho', 'Hr'] and v != 0)
        )
        if flag_suffix:
            features_path = features_path.with_name(
                f'{self.in_file.stem}_{flag_suffix}{cache_ext}')
        else:
            features_path = features_path.with_name(
                f'{self.in_file.stem}{cache_ext}')

        force_generate = self.flags.get('G', 0) != 0
        with cache_manager.get_lock(features_path):
            features = cache_manager.load_features_cache(features_path, force_generate, source_path=self.in_file)
            if features is not None:
                self._feature_cache_hit = True
                return features
            self._feature_cache_hit = False
            logging.info(f'{features_path.name} not found or forcing generation. Generating features.')
            features = self.generate_features(features_path)
            return cache_manager.save_features_cache(
                features_path, features, force_generate=force_generate, source_path=self.in_file
            )

    def _needs_hnsep_separation(self, breath, voicing, tension, openness=0, singer_formant=0):
        if tension != 0 or openness != 0 or singer_formant != 0:
            return True
        elif breath == voicing:
            return False
        return True

    def _apply_simple_scaling(self, wave, breath):
        breath = np.clip(breath, 0, 500)
        scale_factor = breath / 100
        logging.debug(f'Applying simple scaling with factor: {scale_factor}')
        return wave * scale_factor

    def generate_features(self, features_path):
        wave_np = read_wav(self.in_file)
        self._input_samples = int(len(wave_np))

        breath = self.flags.get("Hb", 100)
        voicing = self.flags.get("Hv", 100)
        tension = self.flags.get("Ht", 0)
        openness = self.flags.get("Ho", 0)
        singer_formant = self.flags.get("Hr", 0)
        logging.debug(f'breath: {breath}, voicing: {voicing}, tension: {tension}, openness: {openness}, singer_formant: {singer_formant}')

        gender = self.flags.get("g", 0)
        if gender is None:
            gender = 0
        gender = np.clip(gender, -100, 100)
        logging.debug(f'gender: {gender}')

        torch_gpu = getattr(models, 'torch_uses_gpu', CONFIG.device.type != 'cpu')
        hnsep_gpu = getattr(models, 'hnsep_uses_gpu', False) or torch_gpu
        needs_hnsep = self._needs_hnsep_separation(breath, voicing, tension, openness, singer_formant)
        numpy_mel = getattr(models, 'numpy_mel_analyzer', None)
        numpy_hnsep = getattr(models, 'numpy_hnsep_model', None)
        numpy_hnsep_ok = (not needs_hnsep) or (
            numpy_hnsep is not None
            and getattr(numpy_hnsep, 'session', None) is not None
            and getattr(models, 'hnsep_model', None) is not None
            and getattr(numpy_hnsep, 'session', None) is getattr(models.hnsep_model, 'session', None)
        )

        # Pure NumPy/SciPy ONNX fast-path: avoids torch Tensor allocations on CPU/DirectML when no tension filter is active
        if (
            CONFIG.device.type == 'cpu'
            and tension == 0
            and openness == 0
            and singer_formant == 0
            and numpy_mel is not None
            and numpy_hnsep_ok
        ):
            if needs_hnsep:
                hnsep_cache_path = self.in_file.with_name(f'{self.in_file.stem}_hnsep')
                force_generate = self.flags.get('G', 0) != 0
                with cache_manager.get_lock(hnsep_cache_path):
                    seg_output = cache_manager.load_hnsep_cache(
                        hnsep_cache_path, 'cpu', force_generate, source_path=self.in_file
                    )
                    if seg_output is None:
                        self._hnsep_cache_hit = False
                        logging.info(f'Generating hnsep features (NumPy ONNX) for {hnsep_cache_path.name}')
                        with _gpu_lock(hnsep_gpu):
                            seg_np = numpy_hnsep.predict_from_audio(wave_np)
                        seg_tensor = torch.from_numpy(np.ascontiguousarray(seg_np, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
                        saved_tensor = cache_manager.save_hnsep_cache(
                            hnsep_cache_path,
                            seg_tensor,
                            device='cpu',
                            force_generate=force_generate,
                            source_path=self.in_file,
                        )
                        seg_np = saved_tensor.squeeze(0).squeeze(0).cpu().numpy()
                    else:
                        self._hnsep_cache_hit = True
                        seg_np = seg_output.squeeze(0).squeeze(0).cpu().numpy()

                breath = float(np.clip(breath, 0, 500))
                voicing = float(np.clip(voicing, 0, 150))
                wave_np = ((breath / 100.0) * (wave_np - seg_np) + (voicing / 100.0) * seg_np).astype(np.float32, copy=False)
            elif breath != 100 or voicing != 100:
                wave_np = self._apply_simple_scaling(wave_np, breath).astype(np.float32, copy=False)

            wave_max = _peak_abs(wave_np)
            if wave_max >= 0.5:
                scale = float(0.5 / wave_max)
                wave_np = (wave_np * np.float32(scale)).astype(np.float32, copy=False)
            else:
                scale = 1.0

            mel_origin = numpy_mel(wave_np, -gender * 0.06, 1)
            mel_origin = dynamic_range_compression_np(mel_origin)
            logging.debug('Features generation completed (pure NumPy ONNX fast-path).')
            return {'mel_origin': mel_origin, 'scale': scale}

        wave = torch.from_numpy(wave_np).to(
            dtype=torch.float32, device=CONFIG.device).unsqueeze(0).unsqueeze(0)
        logging.debug(f"wave shape: {wave.shape}")

        if needs_hnsep:
            logging.debug('Hb, Hv, Ht, Ho, or Hr flag requires hnsep separation. Split audio into breath, voicing')

            hnsep_cache_path = self.in_file.with_name(
                f'{self.in_file.stem}_hnsep')

            force_generate = self.flags.get('G', 0) != 0

            with cache_manager.get_lock(hnsep_cache_path):
                seg_output = cache_manager.load_hnsep_cache(
                    hnsep_cache_path, str(CONFIG.device), force_generate, source_path=self.in_file
                )

                if seg_output is None:
                    self._hnsep_cache_hit = False
                    logging.info(f'Generating hnsep features for {hnsep_cache_path.name}')
                    with _gpu_lock(hnsep_gpu), torch.inference_mode():
                        seg_output = models.hnsep_model.predict_fromaudio(wave)
                    seg_output = cache_manager.save_hnsep_cache(
                        hnsep_cache_path,
                        seg_output,
                        device=str(CONFIG.device),
                        force_generate=force_generate,
                        source_path=self.in_file,
                    )
                else:
                    self._hnsep_cache_hit = True

            breath = np.clip(breath, 0, 500)
            voicing = np.clip(voicing, 0, 150)
            with _gpu_lock(torch_gpu), torch.inference_mode():
                if tension != 0 or openness != 0 or singer_formant != 0:
                    tension = np.clip(tension, -100, 100)
                    openness = np.clip(openness, -100, 100)
                    singer_formant = np.clip(singer_formant, -100, 100)
                    b_tension = -tension / 50.0
                    aperiodic_raw = wave - seg_output
                    if voicing > 0 or breath > 0:
                        seg_mod = pre_emphasis_base_tension(
                            seg_output, b_tension, ho=openness, hr=singer_formant
                        )
                    else:
                        seg_mod = torch.zeros_like(seg_output)
                    if breath > 0:
                        aperiodic_mod = couple_aperiodic_to_tension(
                            aperiodic_raw, seg_output, seg_mod, b_tension, ho=openness, hr=singer_formant
                        )
                    else:
                        aperiodic_mod = aperiodic_raw
                    wave = (breath / 100.0) * aperiodic_mod + (voicing / 100.0) * seg_mod
                else:
                    wave = (breath/100)*(wave - seg_output) + \
                        (voicing/100)*seg_output
        elif breath != 100 or voicing != 100:
            # 当 breath == voicing 且不等于 100 时，应用简单缩放优化
            logging.debug(f'Hb == Hv ({breath}), applying optimized simple scaling instead of hnsep separation')
            with _gpu_lock(torch_gpu), torch.inference_mode():
                wave = self._apply_simple_scaling(wave, breath)

        gender = self.flags.get("g", 0)
        if gender is None:
            gender = 0
        gender = np.clip(gender, -100, 100)
        logging.debug(f'gender: {gender}')

        with _gpu_lock(torch_gpu), torch.inference_mode():
            wave = wave.squeeze(1)  # [1, 1, T] -> [1, T], keep on target device
            wave_max = torch.max(torch.abs(wave))
            if wave_max >= 0.5:
                logging.debug('The audio volume is too high. Scaling down to 0.5')
                # 先缩小到最大0.5
                scale_tensor = 0.5 / wave_max
                wave = wave * scale_tensor
                scale = float(scale_tensor.item())
            else:
                logging.debug('The audio volume is already low enough')
                scale = 1.0

            mel_origin = models.mel_analyzer(
                wave,
                -gender * 0.06, 1).squeeze(0)
            logging.debug(f'mel_origin: {mel_origin.shape}')
            mel_origin = dynamic_range_compression_torch(mel_origin).cpu().numpy()
        logging.debug('Features generation completed.')

        features = {'mel_origin': mel_origin, 'scale': scale}
        return features

    def resample(self, features):
        if str(self.out_file).strip().lower() in ('nul', r'\\.\nul', '//./nul', '/dev/null'):
            logging.info('Null output file. Skipping...')
            return

        self.out_file = Path(self.out_file)

        scale = features['scale']
        logging.debug(f'scale: {scale}')

        mel_origin = features['mel_origin']
        logging.debug(f'mel_origin: {mel_origin.shape}')

        thop_origin = CONFIG.origin_hop_size / CONFIG.sample_rate
        thop = CONFIG.hop_size / CONFIG.sample_rate
        logging.debug(f'thop_origin: {thop_origin}')
        logging.debug(f'thop: {thop}')

        t_area_origin = np.arange(
            mel_origin.shape[1]) * thop_origin + thop_origin / 2
        total_time = t_area_origin[-1] + thop_origin/2
        logging.debug(f"t_area_mel_origin: {t_area_origin.shape}")
        logging.debug(f"total_time: {total_time}")

        vel = np.exp2(1 - self.velocity / 100)
        offset = self.offset / 1000  # start time
        cutoff = self.cutoff / 1000  # end time
        start = offset
        logging.debug(f'vel:{vel}')
        logging.debug(f'offset:{offset}')
        logging.debug(f'cutoff:{cutoff}')

        logging.debug('Calculating timing.')
        if self.cutoff < 0:  # deal with relative end time
            end = start - cutoff
        else:
            end = total_time - cutoff
        con = start + self.consonant / 1000
        logging.debug(f'start:{start}')
        logging.debug(f'end:{end}')
        logging.debug(f'con:{con}')

        logging.debug('Preparing interpolators.')

        length_req = self.length / 1000
        raw_stretch_length = end - con
        stretch_length = raw_stretch_length
        logging.debug(f'length_req: {length_req}')
        logging.debug(f'stretch_length: {stretch_length}')

        # Skip loop reflection on pure fixed-consonant oto entries (`end <= con`, e.g. English VCCV
        # `ng z` / `s k` transitions where `mel_loop` would be empty) so frames past `cutoff` never leak (#37).
        if (CONFIG.loop_mode or self.flags.get("He", 0) != 0) and raw_stretch_length > 1e-6:
            # 添加循环拼接模式
            logging.debug('Looping.')
            con_frame = max(0, min(mel_origin.shape[1] - 1, int((con + thop_origin/2)//thop_origin)))
            end_frame = max(con_frame + 1, min(mel_origin.shape[1], int((end + thop_origin/2)//thop_origin)))
            mel_loop = mel_origin[:, con_frame:end_frame]
            logging.debug(f'mel_loop: {mel_loop.shape}')
            if mel_loop.shape[1] > 0:
                pad_loop_size = int(max(1, length_req//thop_origin + 1))
                logging.debug(f'pad_loop_size: {pad_loop_size}')
                padded_mel = np.pad(mel_loop, pad_width=(
                    (0, 0), (0, pad_loop_size)), mode='reflect')  # 多pad一点
                logging.debug(f'padded_mel: {padded_mel.shape}')
                mel_origin = np.concatenate(
                    (mel_origin[:, :con_frame], padded_mel), axis=1)
                logging.debug(f'mel_origin: {mel_origin.shape}')
                stretch_length = pad_loop_size * thop_origin
                t_area_origin = np.arange(
                    mel_origin.shape[1]) * thop_origin + thop_origin / 2
                total_time = t_area_origin[-1] + thop_origin/2
                logging.debug(f'new_total_time: {total_time}')

        if stretch_length <= 1e-6:
            logging.warning(f'stretch_length ({stretch_length:.4f}s) <= 0, clamping scaling_ratio to 1.0')
            scaling_ratio = 1.0
        elif stretch_length < length_req:
            logging.debug('stretch_length < length_req')
            scaling_ratio = length_req / stretch_length
        else:
            logging.debug('stretch_length >= length_req, no stretching needed.')
            scaling_ratio = 1.0

        def stretch(t, con, scaling_ratio):
            return np.where(t < vel*con, t/vel, con + (t - vel*con) / scaling_ratio)

        stretched_n_frames = max(1, int((con*vel + max(0.0, total_time - con)
                              * scaling_ratio) // thop + 1))
        stretched_t_mel = np.arange(stretched_n_frames) * thop + thop / 2
        logging.debug(f'stretched_n_frames: {stretched_n_frames}')
        logging.debug(f'stretched_t_mel: {stretched_t_mel.shape}')

        # 在start左边的mel帧数
        start_left_mel_frames = (start*vel + thop/2)//thop
        if start_left_mel_frames > CONFIG.fill:
            cut_left_mel_frames = start_left_mel_frames - CONFIG.fill
        else:
            cut_left_mel_frames = 0
        logging.debug(f'start_left_mel_frames: {start_left_mel_frames}')
        logging.debug(f'cut_left_mel_frames: {cut_left_mel_frames}')

        # 在length_req+con右边的mel帧数
        end_right_mel_frames = stretched_n_frames - \
            (length_req+con*vel + thop/2)//thop
        if end_right_mel_frames > CONFIG.fill:
            cut_right_mel_frames = end_right_mel_frames - CONFIG.fill
        else:
            cut_right_mel_frames = 0
        logging.debug(f'end_right_mel_frames: {end_right_mel_frames}')
        logging.debug(f'cut_right_mel_frames: {cut_right_mel_frames}')

        logging.debug(f'length_req: {length_req}')
        logging.debug(f'stretch_length: {stretch_length}')
        logging.debug(
            f'(length_req+con*vel + thop/2)//thop: {(length_req+con*vel + thop/2)//thop}')

        slice_start = max(0, int(cut_left_mel_frames))
        slice_end = max(slice_start + 1, int(stretched_n_frames - cut_right_mel_frames))
        sliced_t_mel = stretched_t_mel[slice_start:slice_end]
        if len(sliced_t_mel) > 0:
            stretched_t_mel = sliced_t_mel
        else:
            cut_left_mel_frames = 0
        logging.debug(f'stretched_t_mel: {stretched_t_mel.shape}')

        t_sample_hi = (
            min(t_area_origin[-1], max(t_area_origin[0], max(start, end)))
            if raw_stretch_length <= 1e-6
            else t_area_origin[-1]
        )
        stretch_t_mel = np.clip(
            stretch(stretched_t_mel, con, scaling_ratio), t_area_origin[0], t_sample_hi)
        logging.debug(f'stretch_t_mel: {stretch_t_mel.shape}')

        new_start = start*vel - cut_left_mel_frames * thop
        new_end = (length_req+con*vel) - cut_left_mel_frames * thop
        logging.debug(f'new_start: {new_start}')
        logging.debug(f'new_end: {new_end}')
        logging.debug(f'stretched_t_mel[0]: {stretched_t_mel[0]}')
        logging.debug(f'stretched_t_mel[-1]: {stretched_t_mel[-1]}')

        # Vectorized O(N) uniform-grid linear interpolation (replaces scipy.interpolate.interp1d)
        n_origin = mel_origin.shape[1]
        if n_origin <= 1:
            mel_render = np.repeat(mel_origin, len(stretch_t_mel), axis=1)
        else:
            pos = (stretch_t_mel - t_area_origin[0]) / thop_origin
            pos = np.clip(pos, 0.0, float(n_origin - 1))
            idx0 = np.floor(pos).astype(np.intp)
            idx1 = np.minimum(idx0 + 1, n_origin - 1)
            frac = (pos - idx0).astype(mel_origin.dtype)[np.newaxis, :]
            mel_render = mel_origin[:, idx0] * (1.0 - frac) + mel_origin[:, idx1] * frac
        logging.debug(f'mel_render: {mel_render.shape}')

        t = np.arange(mel_render.shape[1]) * thop
        logging.debug(f't: {t.shape}')
        logging.debug('Calculating pitch.')
        # Calculate pitch in MIDI note number terms
        pitch = self.pitchbend / 100 + self.pitch
        t_val_fry = 0.0
        if "t" in self.flags.keys() and self.flags["t"]:
            t_val = np.clip(self.flags["t"], -120, 120)
            pitch = pitch + t_val / 10
            t_val_fry = float(t_val)
        t_pitch = 60 * np.arange(len(pitch)) / (self.tempo * 96) + new_start
        if len(pitch) < 2 or np.all(pitch == pitch[0]):
            const_pitch = float(pitch[0]) if len(pitch) else float(self.pitch)
            pitch_render = np.full(len(t), const_pitch, dtype=np.float64)
            f0_render = np.full(len(t), float(midi_to_hz(const_pitch)), dtype=np.float32)
        else:
            pitch_interp = interp.Akima1DInterpolator(t_pitch, pitch)
            pitch_render = pitch_interp(np.clip(t, new_start, t_pitch[-1]))
            f0_render = midi_to_hz(pitch_render)
        logging.debug(f'f0_render: {f0_render.shape}')

        hg_strength_chk = self.flags.get("HG")
        hg_active = hg_strength_chk is not None and hg_strength_chk > 0
        fry_ctx = None
        if getattr(CONFIG, "auto_vocal_fry", True) and not hg_active:
            fry_ctx = prepare_vocal_fry_excitation(
                pitchbend=self.pitchbend,
                base_pitch_midi=self.pitch,
                t_flag_val=t_val_fry,
                tempo=self.tempo,
                new_start=new_start,
                new_end=new_end,
                t_mel=t,
                f0_render=f0_render,
                mel_render=mel_render,
                sr=CONFIG.sample_rate,
                n_fft=CONFIG.n_fft,
                mel_fmin=CONFIG.mel_fmin,
                mel_fmax=CONFIG.mel_fmax,
                new_con=new_end - length_req,
            )
            if fry_ctx is not None:
                mel_render = fry_ctx["mel_render"]
                f0_render = fry_ctx["f0_render"]

        logging.debug('Cutting mel and f0.')

        vocoder_gpu = (
            getattr(models, 'vocoder_uses_gpu', False)
            or getattr(models, 'ort_uses_gpu', False)
            or getattr(models, 'torch_uses_gpu', CONFIG.device.type != 'cpu')
        )

        t_synth0 = time.perf_counter()
        if CONFIG.model_type == "ckpt":

            mel_render = torch.from_numpy(
                mel_render).unsqueeze(0).to(dtype=torch.float32)
            f0_render = torch.from_numpy(f0_render).unsqueeze(
                0).to(dtype=torch.float32)
            logging.debug(f'mel_render: {mel_render.shape}')
            logging.debug(f'f0_render: {f0_render.shape}')

            logging.debug('Rendering audio.')

            with _gpu_lock(vocoder_gpu), torch.inference_mode():
                wav_con = models.vocoder.spec2wav_torch(mel_render.to(
                    CONFIG.device), f0=f0_render.to(CONFIG.device))
            cut_l = max(0, int(new_start * CONFIG.sample_rate))
            cut_r = max(cut_l + 1, int(new_end * CONFIG.sample_rate))
            render = wav_con[cut_l:cut_r].to('cpu').numpy()
            logging.debug(f'cut_l:{cut_l}')
            logging.debug(
                f'cut_r:{len(wav_con)-cut_r}')
            logging.debug(
                f'mel_l:{(cut_l+256)//CONFIG.hop_size}')
            logging.debug(
                f'mel_r:{(len(wav_con)-cut_r+256)//CONFIG.hop_size}')

            logging.debug(f'wav_con: {wav_con.shape}')
            logging.debug(f'render: {render.shape}')
        elif CONFIG.model_type == "onnx":
            logging.debug('Rendering audio.')
            mel = np.ascontiguousarray(mel_render.T[np.newaxis, :, :], dtype=np.float32)
            f0 = np.ascontiguousarray(f0_render[np.newaxis, :], dtype=np.float32)
            input_data = {'mel': mel, 'f0': f0}
            with _gpu_lock(vocoder_gpu):
                output = models.ort_session.run(['waveform'], input_data)[0]
            wav_con = output[0]

            cut_l = max(0, int(new_start * CONFIG.sample_rate))
            cut_r = max(cut_l + 1, int(new_end * CONFIG.sample_rate))
            render = wav_con[cut_l:cut_r]
            logging.debug(f'cut_l:{cut_l}')
            logging.debug(
                f'cut_r:{len(wav_con)-cut_r}')
            logging.debug(
                f'mel_l:{(cut_l+256)//CONFIG.hop_size}')
            logging.debug(
                f'mel_r:{(len(wav_con)-cut_r+256)//CONFIG.hop_size}')

            logging.debug(f'wav_con: {wav_con.shape}')
            logging.debug(f'render: {render.shape}')
        else:
            raise ValueError(f"Unsupported model type: {CONFIG.model_type}")
        self._synthesis_ms = (time.perf_counter() - t_synth0) * 1000.0
        t_post0 = time.perf_counter()

        # 添加幅度调制
        A_flag = self.flags.get('A') or 0
        if A_flag != 0:
            logging.debug(f'Applying Amplitude Modulation A={A_flag}')
            A_clamped = np.clip(A_flag, -100, 100)

            if len(pitch_render) > 1 and len(t) > 1 and len(render) > 0:
                pitch_derivative = np.gradient(pitch_render, thop)
                gain_at_mel_frames = 5**((10**-4) *
                                         A_clamped * pitch_derivative)
                num_samples = len(render)
                audio_time_vector = np.linspace(
                    new_start, new_end, num=num_samples, endpoint=False)

                interpolated_gain = np.interp(audio_time_vector,
                                              t,  # Time points for gain_at_mel_frames
                                              gain_at_mel_frames,
                                              # Value for time < t[0]
                                              left=gain_at_mel_frames[0],
                                              right=gain_at_mel_frames[-1]).astype(np.float32, copy=False)  # Value for time > t[-1]

                render = render * interpolated_gain
                logging.debug('Amplitude modulation applied.')
            else:
                logging.warning(
                    "Not enough pitch points (>1) to calculate derivative for Amplitude Modulation.")

        if scale != 1.0:
            render = render * np.float32(1.0 / scale)

        if "HG" in self.flags.keys():
            hg_strength = self.flags['HG']
            if hg_strength is not None and hg_strength > 0:
                hg_clamped = float(np.clip(hg_strength, 0, 100))
                render = growl(
                    render, CONFIG.sample_rate, frequency=80.0, strength=hg_clamped / 100.0)

        # normalize using loudness_norm
        if CONFIG.wave_norm:
            if "P" in self.flags.keys():
                p_strength = self.flags['P']
                if p_strength is not None:
                    if p_strength > 0:
                        render = loudness_norm(
                            render, CONFIG.sample_rate, peak=-1, loudness=-16.0, block_size=0.400, strength=p_strength)
                else:
                    render = loudness_norm(
                        render, CONFIG.sample_rate, peak=-1, loudness=-16.0, block_size=0.400)

        if fry_ctx is not None:
            render = apply_lf_vocal_fry(render, fry_ctx, CONFIG.sample_rate)

        volume_scale = self.volume / 100.0
        raw_peak = _peak_abs(render)
        scaled_peak = raw_peak * abs(volume_scale)
        if scaled_peak > CONFIG.peak_limit and scaled_peak > 1e-8:
            final_gain = (volume_scale * CONFIG.peak_limit) / scaled_peak
        else:
            final_gain = volume_scale
        if final_gain != 1.0:
            render = render * np.float32(final_gain)

        self._output_samples = int(len(render))
        save_wav(self.out_file, render)
        self._postprocess_ms = (time.perf_counter() - t_post0) * 1000.0
