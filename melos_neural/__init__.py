"""Melos v0.3 Neural Acoustic Upgrade Package.

Modules:
- dsp_compat: Bit-exact Melos 44.1kHz/hop512/128-bin Slaney Mel & Praat F0 extraction,
  1:1 Rust mechanical degradation operators, and frozen PC-NSF-HiFiGAN perceptual loss.
- models:
    * MelosSustainCoartNet (Scheme 1): Anchor-Conditioned Multi-Step Rectified Flow
      for natural long-note sustain & cross-note formant coarticulation.
    * MelosStyleAdapterNet (Scheme 3): FiLM-Conditioned Mel+Excitation Style & Subharmonic
      Growl Adapter with exact zero-point analytical gating.
- preprocess: Multi-core 36-CPU feature & phoneme-aligned corpus builder for
  GTSinger (9 langs), OpenCPOP, and VocalSet/Growl corpora.
- train_sustain_coart: V100 FP16+GradScaler Rectified Flow + 4-Step Reflow + Vocoder perceptual trainer.
- train_style_adapter: V100 FP16+GradScaler Paired Phoneme-SoftDTW + Multi-Scale Spectral Discriminator trainer.
- export_onnx: Opset-17 DirectML / CoreML / CPU verified ONNX exporter & parity verifier.
"""
