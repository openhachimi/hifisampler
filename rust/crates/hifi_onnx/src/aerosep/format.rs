#![allow(clippy::manual_is_multiple_of)]
//! Adapted from KCKT0112/AeroSep (<https://github.com/KCKT0112/AeroSep>).
//! Licensed under the MIT License (Copyright (c) 2026 AeroSep Contributors).

use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const MAGIC: &[u8; 8] = b"ASPM\x01\x00\x00\x00";

#[derive(Debug, Clone, Deserialize)]
pub struct AeroSepConfigMeta {
    #[serde(default = "default_sr")]
    pub sample_rate: u32,
    #[serde(default = "default_nfft")]
    pub n_fft: usize,
    #[serde(default = "default_hop")]
    pub hop_length: usize,
    #[serde(default = "default_win")]
    pub win_length: usize,
    #[serde(default = "default_bins")]
    pub active_bins: usize,
    #[serde(default = "default_fold")]
    pub fold_factor: usize,
    #[serde(default = "default_base_ch")]
    pub base_channels: usize,
    #[serde(default = "default_fine_ch")]
    pub fine_channels: usize,
}

fn default_sr() -> u32 {
    48_000
}
fn default_nfft() -> usize {
    2048
}
fn default_hop() -> usize {
    480
}
fn default_win() -> usize {
    1920
}
fn default_bins() -> usize {
    1024
}
fn default_fold() -> usize {
    16
}
fn default_base_ch() -> usize {
    64
}
fn default_fine_ch() -> usize {
    16
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntryMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AspmHeader {
    pub format: String,
    pub quant: String,
    pub step: usize,
    pub model_config: AeroSepConfigMeta,
    pub tensors: Vec<TensorEntryMeta>,
}

pub struct LoadedTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct AspmArchive {
    pub header: AspmHeader,
    tensors: HashMap<String, LoadedTensor>,
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

const MAX_ASPM_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_ASPM_TENSOR_ELEMENTS: usize = 64 * 1024 * 1024;

impl AspmArchive {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read model file {}: {e}", path.display()))?;
        if raw.len() < 16 || &raw[0..8] != MAGIC {
            return Err(format!("Invalid ASPM model header in {}", path.display()));
        }
        let hdr_len_u64 = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let hdr_len = usize::try_from(hdr_len_u64)
            .ok()
            .filter(|&n| n <= MAX_ASPM_HEADER_BYTES)
            .ok_or_else(|| format!("ASPM header size exceeds limit in {}", path.display()))?;
        let hdr_end = 16usize
            .checked_add(hdr_len)
            .filter(|&end| end <= raw.len())
            .ok_or_else(|| format!("Truncated ASPM JSON header in {}", path.display()))?;
        let header: AspmHeader = serde_json::from_slice(&raw[16..hdr_end])
            .map_err(|e| format!("failed to parse ASPM JSON header: {e}"))?;
        let blob_start = hdr_end
            .div_ceil(64)
            .checked_mul(64)
            .filter(|&s| s <= raw.len())
            .ok_or_else(|| "Truncated ASPM tensor payload".to_string())?;
        let blob = &raw[blob_start..];

        let mut tensors = HashMap::with_capacity(header.tensors.len().min(4096));
        for meta in &header.tensors {
            let end = meta
                .offset
                .checked_add(meta.nbytes)
                .ok_or_else(|| "tensor offset overflow".to_string())?;
            if end > blob.len() {
                return Err(format!(
                    "Tensor {} exceeds file bounds ({} > {})",
                    meta.name,
                    end,
                    blob.len()
                ));
            }
            let slice = &blob[meta.offset..end];
            let numel: usize = meta
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .filter(|&n| n <= MAX_ASPM_TENSOR_ELEMENTS)
                .ok_or_else(|| format!("Tensor {} shape overflow or exceeds limit", meta.name))?;

            let mut data = match meta.dtype.as_str() {
                "f32" => {
                    let expected = numel
                        .checked_mul(4)
                        .ok_or_else(|| format!("f32 byte size overflow for {}", meta.name))?;
                    if slice.len() != expected {
                        return Err(format!("f32 size mismatch for {}", meta.name));
                    }
                    let mut v = Vec::with_capacity(numel);
                    for ch in slice.as_chunks::<4>().0 {
                        v.push(f32::from_le_bytes(*ch));
                    }
                    v
                }
                "f16" => {
                    let expected = numel
                        .checked_mul(2)
                        .ok_or_else(|| format!("f16 byte size overflow for {}", meta.name))?;
                    if slice.len() != expected {
                        return Err(format!("f16 size mismatch for {}", meta.name));
                    }
                    let mut v = Vec::with_capacity(numel);
                    for ch in slice.as_chunks::<2>().0 {
                        v.push(f16_to_f32(u16::from_le_bytes(*ch)));
                    }
                    v
                }
                "q8_0" => {
                    let expected = (numel / 32)
                        .checked_mul(34)
                        .ok_or_else(|| format!("q8_0 byte size overflow for {}", meta.name))?;
                    if numel % 32 != 0 || slice.len() != expected {
                        return Err(format!("q8_0 size mismatch for {}", meta.name));
                    }
                    let mut v = Vec::with_capacity(numel);
                    for blk in slice.as_chunks::<34>().0 {
                        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &qb in &blk[2..34] {
                            v.push((qb as i8 as f32) * scale);
                        }
                    }
                    v
                }
                other => {
                    return Err(format!(
                        "Unsupported tensor dtype `{}` on {}",
                        other, meta.name
                    ));
                }
            };
            for val in &mut data {
                if !val.is_finite() {
                    *val = 0.0;
                }
            }
            tensors.insert(
                meta.name.clone(),
                LoadedTensor {
                    shape: meta.shape.clone(),
                    data,
                },
            );
        }

        Ok(Self { header, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&LoadedTensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor `{}` in ASPM archive", name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get_1d(&self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let t = self.get(name)?;
        if t.data.len() != expected_len {
            return Err(format!(
                "Tensor `{}` expected len {}, got {:?}",
                name, expected_len, t.shape
            ));
        }
        Ok(t.data.clone())
    }
}
