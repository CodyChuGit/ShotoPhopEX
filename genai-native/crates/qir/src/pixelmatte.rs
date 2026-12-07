//! PixelMatte (PRX-7B): trimap matting in one evaluation of a pixel-space diffusion transformer,
//! then a small high-pass refiner at full size. Ported from the published code
//! (White-YC/pixelmatte at commit c36d2dc, `pixelmatte/prx.py`, `refiner.py`, `pipeline.py`,
//! `trimap.py`, Apache-2.0); the checkpoint (`PRX-7B/config.json` + `model.safetensors`) is the
//! user's own download.
//!
//! The transformer reads one token sequence `[noisy matte] [image] [trimap]` (16-pixel patches,
//! the three segments at the same 2-D rotary positions, a learned vector on the last two) and
//! attends to a fixed prompt's stored features; the clean matte is predicted from the first
//! segment in one step. LayerShift adds one learned vector per block, before its MLP, to the
//! matte tokens whose patch touches the trimap's unknown band. The network runs with the short
//! side at the checkpoint's `resolution` (1024); its matte comes back to the picture's size and
//! the refiner corrects its fine detail there, inside the unknown band only.
//!
//! On CUDA the transformer runs in bf16 as the reference's autocast does (layer norms and the
//! modulation in f32, the residual stream bf16); on the CPU everything is f32 (the parity test).

use crate::Result;
use candle_core::{DType, Device, Tensor, D};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// The models folder's subdirectory for PixelMatte checkpoints.
pub const DIR: &str = "pixelmatte";
/// The checkpoint the app runs (Hugging Face `WhiteYC/PixelMatte`, folder `PRX-7B`).
pub const PRX_DIR: &str = "PRX-7B";
/// The longest side the network is given. The reference sizes the short side to 1024 and, with
/// no limit, a tall 445×1085 crop ran at 2496 on its long side and came back a flat grey band of
/// 16-pixel blocks (5090, 2026-12-06); 2048 and below matched ViTMatte there.
pub const MAX_LONG_SIDE: usize = 2048;
/// The trimap's values.
pub const BACKGROUND: u8 = 0;
pub const UNKNOWN: u8 = 128;
pub const FOREGROUND: u8 = 255;
/// The refiner's receptive radius in pixels: the stem, eight blocks of a dilated and a plain
/// 3×3 (dilations 1, 2, 4, 8 twice), the head. Tiles carry this much margin, so a tiled residual
/// is the whole picture's exactly.
const REFINER_HALO: usize = 40;
/// Output pixels of one refiner tile side on a large picture (the 3×3 convolutions' im2col over
/// 96 channels: a 464² input tile builds 0.74 GB of f32 scratch).
const REFINER_TILE: usize = 384;
/// Rows of one band of the refiner's Gaussian (145 taps at sigma 24) in one go.
const BLUR_ROWS: usize = 256;

#[derive(Clone, Debug, Deserialize)]
pub struct RefinerConfig {
    pub channels: usize,
    pub dilations: Vec<usize>,
    pub sigma: f64,
    pub amplitude: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BackboneConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub context_in_dim: usize,
    pub hidden_size: usize,
    pub mlp_ratio: f64,
    pub num_heads: usize,
    pub depth: usize,
    pub axes_dim: Vec<usize>,
    pub theta: f64,
    pub time_factor: f64,
    pub time_max_period: f64,
    pub bottleneck_size: usize,
}

/// A checkpoint's `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub backbone_type: String,
    pub resolution: usize,
    pub patch_size: usize,
    pub noise_scale: f64,
    #[serde(default = "bilinear")]
    pub downscale: String,
    pub refiner: RefinerConfig,
    pub backbone: BackboneConfig,
}

fn bilinear() -> String {
    "bilinear".into()
}

/// The PRX checkpoint folder under `root`: `pixelmatte/PRX-7B/` (Hugging Face's layout) or
/// `pixelmatte/` itself, holding `config.json` (backbone `prx`) and `model.safetensors`.
pub fn find(root: &Path) -> Option<PathBuf> {
    [root.join(DIR).join(PRX_DIR), root.join(DIR)].into_iter().find(|d| {
        d.join("model.safetensors").is_file()
            && std::fs::read_to_string(d.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Config>(&s).ok())
                .is_some_and(|c| c.backbone_type == "prx")
    })
}

/// Any single-channel trimap to 0 / 128 / 255: up to 10 is background, from 245 foreground
/// (`normalize_trimap`).
pub fn normalize_trimap(t: &[u8]) -> Vec<u8> {
    t.iter()
        .map(|v| match *v {
            0..=10 => BACKGROUND,
            245..=255 => FOREGROUND,
            _ => UNKNOWN,
        })
        .collect()
}

/// The network's `(height, width)` for a `width × height` picture: the short side at
/// `short_side`, the aspect kept, each side a multiple of `multiple` (rounded to the nearest),
/// the long side held to `max_long_side` when it is not 0 (`_working_size`).
pub fn working_size(width: usize, height: usize, short_side: usize, multiple: usize, max_long_side: usize) -> (usize, usize) {
    let mut scale = short_side as f64 / width.min(height) as f64;
    if max_long_side > 0 && width.max(height) as f64 * scale > max_long_side as f64 {
        scale = max_long_side as f64 / width.max(height) as f64;
    }
    let side = |v: usize| multiple.max(round_half_even(v as f64 * scale / multiple as f64) as usize * multiple);
    (side(height), side(width))
}

/// Python's `round`: halves to even.
fn round_half_even(v: f64) -> f64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - v.signum()
    } else {
        r
    }
}

// --- Pillow-compatible resizes (8-bit, the reference's `Image.resize`) ---

/// Pillow's resampling coefficients for one axis (`precompute_coeffs`): a filter of `support`
/// widened by the scale when shrinking, normalised, in 22-bit fixed point.
fn pil_coefficients(input: usize, output: usize, support: f64, filter: impl Fn(f64) -> f64) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = support * filter_scale;
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as isize).max(0) as usize;
            let hi = ((center + support + 0.5) as isize).clamp(0, input as isize) as usize;
            let w: Vec<f64> = (lo..hi).map(|j| filter((j as f64 - center + 0.5) / filter_scale)).collect();
            let sum: f64 = w.iter().sum();
            let k = w.into_iter().map(|v| if sum != 0.0 { v / sum } else { v }).map(|v| (v * (1u64 << 22) as f64).round() as i32).collect();
            (lo, k)
        })
        .collect()
}

/// One Pillow pass along an axis of `channels`-interleaved 8-bit pixels, `w × h` in: along the
/// rows (`horizontal`, to `out` columns) or the columns (to `out` rows).
fn pil_pass(src: &[u8], w: usize, h: usize, channels: usize, out: usize, horizontal: bool) -> Vec<u8> {
    let tri = |x: f64| {
        let x = x.abs();
        if x < 1.0 {
            1.0 - x
        } else {
            0.0
        }
    };
    let clip = |s: i64| ((s + (1 << 21)) >> 22).clamp(0, 255) as u8;
    let co = pil_coefficients(if horizontal { w } else { h }, out, 1.0, tri);
    let (ow, oh) = if horizontal { (out, h) } else { (w, out) };
    let mut dst = vec![0u8; ow * oh * channels];
    for y in 0..oh {
        for x in 0..ow {
            let (lo, k) = &co[if horizontal { x } else { y }];
            for c in 0..channels {
                let s: i64 = k
                    .iter()
                    .enumerate()
                    .map(|(j, k)| {
                        let (sx, sy) = if horizontal { (lo + j, y) } else { (x, lo + j) };
                        src[(sy * w + sx) * channels + c] as i64 * *k as i64
                    })
                    .sum();
                dst[(y * ow + x) * channels + c] = clip(s);
            }
        }
    }
    dst
}

/// `Image.resize((ow, oh), Image.BILINEAR)` of `channels`-interleaved 8-bit pixels: two passes,
/// each skipped when its side keeps its size, the vertical first when the height shrinks by more
/// than twice what the width does (Pillow 11+'s `ImagingResampleInner`; the order changes the
/// rounding of the 8-bit intermediate).
pub fn pil_resize_bilinear(src: &[u8], w: usize, h: usize, channels: usize, ow: usize, oh: usize) -> Vec<u8> {
    let (dy, dx) = (h as i64 - oh as i64, w as i64 - ow as i64);
    let horizontal_first = !(dy > 0 && dy > dx * 2);
    let (need_h, need_v) = (ow != w, oh != h);
    match (horizontal_first, need_h, need_v) {
        (_, false, false) => src.to_vec(),
        (_, true, false) => pil_pass(src, w, h, channels, ow, true),
        (_, false, true) => pil_pass(src, w, h, channels, oh, false),
        (true, true, true) => pil_pass(&pil_pass(src, w, h, channels, ow, true), ow, h, channels, oh, false),
        (false, true, true) => pil_pass(&pil_pass(src, w, h, channels, oh, false), w, oh, channels, ow, true),
    }
}

/// `Image.resize((ow, oh), Image.NEAREST)` of one 8-bit channel (`ImagingScaleAffine`): the
/// source of output `i` is the floor of `scale / 2 + i · scale`, accumulated by repeated
/// addition as Pillow does.
pub fn pil_resize_nearest(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let table = |input: usize, output: usize| -> Vec<usize> {
        let a = input as f64 / output as f64;
        let mut o = a * 0.5;
        (0..output)
            .map(|_| {
                let i = (o as usize).min(input - 1);
                o += a;
                i
            })
            .collect()
    };
    let (xs, ys) = (table(w, ow), table(h, oh));
    let mut out = Vec::with_capacity(ow * oh);
    for y in ys {
        out.extend(xs.iter().map(|x| src[y * w + x]));
    }
    out
}

/// torch's `F.interpolate(mode="bilinear", align_corners=False)` of one f32 plane.
pub fn torch_resize_bilinear(src: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let axis = |input: usize, output: usize| -> Vec<(usize, usize, f32)> {
        let scale = input as f32 / output as f32;
        (0..output)
            .map(|i| {
                let s = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (s as usize).min(input - 1);
                let i1 = (i0 + 1).min(input - 1);
                (i0, i1, s - i0 as f32)
            })
            .collect()
    };
    let (xs, ys) = (axis(w, ow), axis(h, oh));
    let mut out = Vec::with_capacity(ow * oh);
    for &(y0, y1, ly) in &ys {
        for &(x0, x1, lx) in &xs {
            let at = |y: usize, x: usize| src[y * w + x];
            out.push((1.0 - ly) * ((1.0 - lx) * at(y0, x0) + lx * at(y0, x1)) + ly * ((1.0 - lx) * at(y1, x0) + lx * at(y1, x1)));
        }
    }
    out
}

/// torch's `F.interpolate(mode="area")` (adaptive average pooling) of one f32 plane.
pub fn torch_resize_area(src: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let span = |i: usize, input: usize, output: usize| (i * input / output, ((i + 1) * input).div_ceil(output));
    let mut out = Vec::with_capacity(ow * oh);
    for y in 0..oh {
        let (y0, y1) = span(y, h, oh);
        for x in 0..ow {
            let (x0, x1) = span(x, w, ow);
            let mut s = 0.0f32;
            for yy in y0..y1 {
                s += src[yy * w + x0..yy * w + x1].iter().sum::<f32>();
            }
            out.push(s / ((y1 - y0) * (x1 - x0)) as f32);
        }
    }
    out
}

// --- the transformer ---

struct Linear {
    w: Tensor,
    b: Option<Tensor>,
}

impl Linear {
    /// `x (L, in)` → `(L, out)`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.to_dtype(self.w.dtype())?.matmul(&self.w.t()?)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

struct Weights {
    st: candle_core::safetensors::MmapedSafetensors,
    device: Device,
    dtype: DType,
}

impl Weights {
    fn get(&self, name: &str, dtype: DType) -> Result<Tensor> {
        Ok(self.st.load(name, &self.device).map_err(|e| anyhow::anyhow!("PixelMatte {name}: {e}"))?.to_dtype(dtype)?)
    }

    fn linear(&self, prefix: &str, bias: bool) -> Result<Linear> {
        Ok(Linear {
            w: self.get(&format!("{prefix}.weight"), self.dtype)?,
            b: if bias { Some(self.get(&format!("{prefix}.bias"), self.dtype)?) } else { None },
        })
    }
}

/// `LayerNorm(elementwise_affine=False, eps=1e-6)` over the last dim, in f32.
fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(xc.broadcast_div(&(var + 1e-6)?.sqrt()?)?)
}

/// The reference's `RMSNorm` (eps 1e-6): statistics in f32, the result in the weight's dtype.
fn rms_norm(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let r = (xf.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    Ok(xf.broadcast_mul(&r)?.to_dtype(weight.dtype())?.broadcast_mul(weight)?)
}

/// `[cos(t·f), sin(t·f)]` with `f = exp(-ln(max_period) · i / half)` (`timestep_embedding`).
fn timestep_embedding(t: f64, dim: usize, max_period: f64, scale: f64, device: &Device) -> Result<Tensor> {
    let half = dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let f = (-(max_period.ln()) * i as f32 as f64 / half as f64).exp() as f32;
        let e = scale as f32 * (t as f32 * f);
        cos.push(e.cos());
        sin.push(e.sin());
    }
    cos.extend(sin);
    Ok(Tensor::from_vec(cos, (1, dim), device)?)
}

struct Mlp {
    a: Linear,
    b: Linear,
}

impl Mlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.b.forward(&candle_nn::ops::silu(&self.a.forward(x)?)?)
    }
}

struct Block {
    qkv: Linear,
    norm_q: Tensor,
    norm_k: Tensor,
    txt_kv: Linear,
    norm_added_k: Tensor,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    modulation: Linear,
}

struct Prx {
    cfg: BackboneConfig,
    img_in: (Linear, Linear),
    time_in: Mlp,
    txt_in: Linear,
    resolution: Mlp,
    blocks: Vec<Block>,
    final_linear: Linear,
    final_modulation: Linear,
    cond_seg: Tensor,
    layer_shift: Tensor,
    prompt: Tensor,
    dtype: DType,
}

/// `(C, H, W)` → `(rows · cols, C · p · p)` (`img2seq`).
fn img2seq(x: &Tensor, p: usize) -> Result<Tensor> {
    let (c, h, w) = x.dims3()?;
    Ok(x.reshape((c, h / p, p, w / p, p))?.permute((1, 3, 0, 2, 4))?.reshape(((h / p) * (w / p), c * p * p))?)
}

/// `(rows · cols, C · p · p)` → `(C, H, W)` (`seq2img`).
fn seq2img(s: &Tensor, p: usize, h: usize, w: usize) -> Result<Tensor> {
    let c = s.dim(1)? / (p * p);
    Ok(s.reshape((h / p, w / p, c, p, p))?.permute((2, 0, 3, 1, 4))?.reshape((c, h, w))?)
}

/// The interleaved rotary tables for `rows × cols` positions, repeated for each segment: the
/// first `axes_dim[0] / 2` pairs turn with the row, the rest with the column (`rope_table`).
/// Returns `(cos, sin)`, each `(segments · rows · cols, head_dim / 2)` f32.
fn rope_tables(rows: usize, cols: usize, segments: usize, axes: &[usize], theta: f64, device: &Device) -> Result<(Tensor, Tensor)> {
    let pairs: usize = axes.iter().map(|d| d / 2).sum();
    let n = rows * cols;
    let mut cos = Vec::with_capacity(n * pairs);
    let mut sin = Vec::with_capacity(n * pairs);
    for r in 0..rows {
        for c in 0..cols {
            for (i, d) in axes.iter().enumerate() {
                let pos = if i == 0 { r } else { c } as f64;
                for k in (0..*d).step_by(2) {
                    let omega = 1.0 / theta.powf(k as f64 / *d as f64);
                    let a = pos * omega;
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                }
            }
        }
    }
    let cos = Tensor::from_vec(cos, (n, pairs), device)?;
    let sin = Tensor::from_vec(sin, (n, pairs), device)?;
    let rep = |t: Tensor| -> Result<Tensor> { Ok(Tensor::cat(&vec![t; segments], 0)?) };
    Ok((rep(cos)?, rep(sin)?))
}

/// The interleaved rotation of `x (L, H, D)` (pairs `2i, 2i + 1`) in f32, back in `x`'s dtype.
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (l, h, d) = x.dims3()?;
    let xf = x.to_dtype(DType::F32)?.reshape((l, h, d / 2, 2))?;
    let x0 = xf.narrow(3, 0, 1)?.squeeze(3)?;
    let x1 = xf.narrow(3, 1, 1)?.squeeze(3)?;
    let (c, s) = (cos.unsqueeze(1)?, sin.unsqueeze(1)?);
    let o0 = (x0.broadcast_mul(&c)? - x1.broadcast_mul(&s)?)?;
    let o1 = (x0.broadcast_mul(&s)? + x1.broadcast_mul(&c)?)?;
    Ok(Tensor::stack(&[o0, o1], 3)?.reshape((l, h, d))?.to_dtype(x.dtype())?)
}

/// `softmax(q kᵀ / √D) v` for `q (L, H, D)` against `k`, `v (S, H, D)`; `(L, H · D)`.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (l, h, d) = q.dims3()?;
    let scale = 1.0 / (d as f64).sqrt();
    #[cfg(feature = "flash")]
    if q.device().is_cuda() && q.dtype() == DType::BF16 && d == crate::flash::HEAD_DIM {
        let out =
            crate::flash::attention(&q.unsqueeze(0)?.transpose(1, 2)?, &k.unsqueeze(0)?.transpose(1, 2)?, &v.unsqueeze(0)?.transpose(1, 2)?, scale as f32)?;
        return Ok(out.reshape((l, h * d))?);
    }
    // Query bands keep the f32 scores near 256 MB.
    let s = k.dim(0)?;
    let rows = ((256usize << 20) / (4 * h * s).max(1)).clamp(16, 4096);
    let kt = k.transpose(0, 1)?.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
    let vh = v.transpose(0, 1)?.to_dtype(DType::F32)?.contiguous()?;
    let qh = q.transpose(0, 1)?.to_dtype(DType::F32)?.contiguous()?;
    let mut outs = Vec::with_capacity(l.div_ceil(rows));
    let mut r0 = 0;
    while r0 < l {
        let n = rows.min(l - r0);
        let scores = (qh.narrow(1, r0, n)?.matmul(&kt)? * scale)?;
        outs.push(candle_nn::ops::softmax_last_dim(&scores)?.matmul(&vh)?);
        r0 += n;
    }
    Ok(Tensor::cat(&outs, 1)?.transpose(0, 1)?.to_dtype(q.dtype())?.reshape((l, h * d))?)
}

impl Block {
    /// `x (L, hidden)`; `txt (T, hidden)`; `vec (1, hidden)`; `shift` `(n, hidden)` added to the
    /// first `n` rows before the MLP.
    fn forward(&self, x: &Tensor, txt: &Tensor, vec: &Tensor, rope: &(Tensor, Tensor), heads: usize, shift: Option<&Tensor>) -> Result<Tensor> {
        let (l, dim) = x.dims2()?;
        let hd = dim / heads;
        let m = self.modulation.forward(&candle_nn::ops::silu(vec)?)?;
        let part = |i: usize| -> Result<Tensor> { Ok(m.narrow(1, i * dim, dim)?.to_dtype(DType::F32)?) };
        let (a_shift, a_scale, a_gate) = (part(0)?, part(1)?, part(2)?);
        let (m_shift, m_scale, m_gate) = (part(3)?, part(4)?, part(5)?);

        let h = layer_norm(x)?.broadcast_mul(&(a_scale + 1.0)?)?.broadcast_add(&a_shift)?;
        let qkv = self.qkv.forward(&h)?.reshape((l, 3, heads, hd))?;
        let q = rms_norm(&qkv.narrow(1, 0, 1)?.squeeze(1)?, &self.norm_q)?;
        let k = rms_norm(&qkv.narrow(1, 1, 1)?.squeeze(1)?, &self.norm_k)?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;
        let t = txt.dim(0)?;
        let tkv = self.txt_kv.forward(txt)?.reshape((t, 2, heads, hd))?;
        let tk = rms_norm(&tkv.narrow(1, 0, 1)?.squeeze(1)?, &self.norm_added_k)?;
        let tv = tkv.narrow(1, 1, 1)?.squeeze(1)?;
        let (q, k) = (apply_rope(&q, &rope.0, &rope.1)?, apply_rope(&k, &rope.0, &rope.1)?);
        let k = Tensor::cat(&[tk.to_dtype(k.dtype())?, k], 0)?;
        let v = Tensor::cat(&[tv.to_dtype(v.dtype())?, v.contiguous()?], 0)?;
        let o = attention(&q, &k.to_dtype(v.dtype())?, &v)?;
        let o = self.out.forward(&o)?;
        let x = (x.to_dtype(DType::F32)? + o.to_dtype(DType::F32)?.broadcast_mul(&a_gate)?)?.to_dtype(x.dtype())?;

        let mut h = layer_norm(&x)?.broadcast_mul(&(m_scale + 1.0)?)?.broadcast_add(&m_shift)?;
        if let Some(s) = shift {
            let n = s.dim(0)?;
            h = Tensor::cat(&[(h.narrow(0, 0, n)? + s.to_dtype(DType::F32)?)?, h.narrow(0, n, l - n)?], 0)?;
        }
        let h = h.to_dtype(self.gate.w.dtype())?;
        let y = (self.gate.forward(&h)?.gelu()? * self.up.forward(&h)?)?;
        let y = self.down.forward(&y)?;
        Ok((x.to_dtype(DType::F32)? + y.to_dtype(DType::F32)?.broadcast_mul(&m_gate)?)?.to_dtype(x.dtype())?)
    }
}

impl Prx {
    fn load(w: &Weights, cfg: &BackboneConfig) -> Result<Self> {
        let dt = w.dtype;
        let lin = |p: &str| w.linear(&format!("model.{p}"), true);
        let mlp = |p: &str| -> Result<Mlp> { Ok(Mlp { a: lin(&format!("{p}.in_layer"))?, b: lin(&format!("{p}.out_layer"))? }) };
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("model.blocks.{i}");
            blocks.push(Block {
                qkv: w.linear(&format!("{p}.attention.img_qkv_proj"), false)?,
                norm_q: w.get(&format!("{p}.attention.norm_q.weight"), dt)?,
                norm_k: w.get(&format!("{p}.attention.norm_k.weight"), dt)?,
                txt_kv: w.linear(&format!("{p}.attention.txt_kv_proj"), false)?,
                norm_added_k: w.get(&format!("{p}.attention.norm_added_k.weight"), dt)?,
                out: w.linear(&format!("{p}.attention.to_out.0"), false)?,
                gate: w.linear(&format!("{p}.gate_proj"), false)?,
                up: w.linear(&format!("{p}.up_proj"), false)?,
                down: w.linear(&format!("{p}.down_proj"), false)?,
                modulation: w.linear(&format!("{p}.modulation.lin"), true)?,
            });
        }
        Ok(Self {
            cfg: cfg.clone(),
            img_in: (lin("img_in.0")?, lin("img_in.1")?),
            time_in: mlp("time_in")?,
            txt_in: lin("txt_in")?,
            resolution: mlp("resolution_embedder.mlp")?,
            blocks,
            final_linear: lin("final_layer.linear")?,
            final_modulation: lin("final_layer.adaLN_modulation.1")?,
            cond_seg: w.get("model.cond_seg", dt)?,
            layer_shift: w.get("model.layer_shift.shift", DType::F32)?,
            prompt: w.get("prompt_embeds", dt)?.squeeze(0)?,
            dtype: dt,
        })
    }

    /// `noise`, `image (3, H, W)` and `trimap (1, H, W)` in [-1, 1] → the clean matte `(3, H, W)` f32.
    fn forward(&self, noise: &Tensor, image: &Tensor, trimap: &Tensor) -> Result<Tensor> {
        let (_, h, w) = image.dims3()?;
        let p = self.cfg.patch_size;
        anyhow::ensure!(h % p == 0 && w % p == 0, "PixelMatte: {w}×{h} is not on {p}-pixel patches");
        let (rows, cols) = (h / p, w / p);
        let n = rows * cols;
        let dev = image.device();
        let seq = Tensor::cat(&[img2seq(noise, p)?, img2seq(image, p)?, img2seq(&trimap.repeat((3, 1, 1))?, p)?], 0)?;
        let img = self.img_in.1.forward(&self.img_in.0.forward(&seq)?)?;
        let img = Tensor::cat(&[img.narrow(0, 0, n)?, img.narrow(0, n, 2 * n)?.broadcast_add(&self.cond_seg)?], 0)?;
        let txt = self.txt_in.forward(&self.prompt)?;
        let te = timestep_embedding(1.0, 256, self.cfg.time_max_period, self.cfg.time_factor, dev)?.to_dtype(self.dtype)?;
        let vec = self.time_in.forward(&te)?;
        let re = Tensor::cat(
            &[timestep_embedding(h as f64, 128, self.cfg.time_max_period, 1.0, dev)?, timestep_embedding(w as f64, 128, self.cfg.time_max_period, 1.0, dev)?],
            1,
        )?;
        let vec = (vec + self.resolution.forward(&re.to_dtype(self.dtype)?)?)?;
        let rope = rope_tables(rows, cols, 3, &self.cfg.axes_dim, self.cfg.theta, dev)?;
        // LayerShift's tokens: matte patches holding at least one unknown pixel (|t| < 0.9).
        let unknown = trimap.abs()?.lt(0.9)?.to_dtype(DType::F32)?.squeeze(0)?;
        let mask = unknown.reshape((rows, p, cols, p))?.max(3)?.max(1)?.reshape((n, 1))?;
        let heads = self.cfg.num_heads;
        let mut x = img;
        for (i, b) in self.blocks.iter().enumerate() {
            let shift = mask.broadcast_mul(&self.layer_shift.narrow(0, i, 1)?)?.to_dtype(self.dtype)?;
            x = b.forward(&x, &txt, &vec, &rope, heads, Some(&shift))?;
        }
        let dim = self.cfg.hidden_size;
        let m = self.final_modulation.forward(&candle_nn::ops::silu(&vec)?)?.to_dtype(DType::F32)?;
        let (shift, scale) = (m.narrow(1, 0, dim)?, m.narrow(1, dim, dim)?);
        let h_ = layer_norm(&x.narrow(0, 0, n)?)?.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;
        let out = self.final_linear.forward(&h_)?.to_dtype(DType::F32)?;
        seq2img(&out, p, h, w)
    }
}

// --- the High-Pass Refiner ---

struct Conv {
    w: Tensor,
    b: Tensor,
    dilation: usize,
}

impl Conv {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv2d(&self.w, self.dilation, 1, self.dilation, 1)?;
        Ok(y.broadcast_add(&self.b.reshape((1, self.b.dim(0)?, 1, 1))?)?)
    }
}

struct Refiner {
    stem: Conv,
    blocks: Vec<(Conv, Conv)>,
    head: Conv,
    amplitude: f64,
    kernel: Tensor,
}

impl Refiner {
    fn load(w: &Weights, cfg: &RefinerConfig) -> Result<Self> {
        let conv = |p: &str, dilation: usize| -> Result<Conv> {
            Ok(Conv { w: w.get(&format!("refiner.{p}.weight"), DType::F32)?, b: w.get(&format!("refiner.{p}.bias"), DType::F32)?, dilation })
        };
        let blocks =
            cfg.dilations.iter().enumerate().map(|(i, d)| Ok((conv(&format!("c1.{i}"), *d)?, conv(&format!("c2.{i}"), 1)?))).collect::<Result<Vec<_>>>()?;
        let radius = (3.0 * cfg.sigma).ceil() as i64;
        let k: Vec<f32> = (-radius..=radius).map(|u| (-((u * u) as f32) / (2.0 * (cfg.sigma * cfg.sigma) as f32)).exp()).collect();
        let sum: f32 = k.iter().sum();
        let k: Vec<f32> = k.into_iter().map(|v| v / sum).collect();
        let n = k.len();
        Ok(Self { stem: conv("stem", 1)?, blocks, head: conv("head", 1)?, amplitude: cfg.amplitude, kernel: Tensor::from_vec(k, (1, 1, 1, n), &w.device)? })
    }

    /// `amplitude · tanh(head(...))` for `(1, 5, H, W)` input.
    fn residual_whole(&self, input: &Tensor) -> Result<Tensor> {
        let mut h = self.stem.forward(input)?;
        for (c1, c2) in &self.blocks {
            h = (&h + c2.forward(&c1.forward(&h.gelu_erf()?)?.gelu_erf()?)?)?;
        }
        Ok((self.head.forward(&h.gelu_erf()?)?.tanh()? * self.amplitude)?)
    }

    /// [`Self::residual_whole`] in tiles of [`REFINER_TILE`] with [`REFINER_HALO`] margins on a
    /// large picture (exact: every output pixel sees its whole receptive field).
    fn residual(&self, input: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = input.dims4()?;
        if h * w <= (REFINER_TILE + 2 * REFINER_HALO).pow(2) {
            return self.residual_whole(input);
        }
        let mut rows = Vec::new();
        for y0 in (0..h).step_by(REFINER_TILE) {
            let y1 = (y0 + REFINER_TILE).min(h);
            let (iy0, iy1) = (y0.saturating_sub(REFINER_HALO), (y1 + REFINER_HALO).min(h));
            let mut tiles = Vec::new();
            for x0 in (0..w).step_by(REFINER_TILE) {
                let x1 = (x0 + REFINER_TILE).min(w);
                let (ix0, ix1) = (x0.saturating_sub(REFINER_HALO), (x1 + REFINER_HALO).min(w));
                let tile = input.narrow(2, iy0, iy1 - iy0)?.narrow(3, ix0, ix1 - ix0)?.contiguous()?;
                let r = self.residual_whole(&tile)?;
                tiles.push(r.narrow(2, y0 - iy0, y1 - y0)?.narrow(3, x0 - ix0, x1 - x0)?.contiguous()?);
            }
            rows.push(Tensor::cat(&tiles, 3)?);
        }
        Ok(Tensor::cat(&rows, 2)?)
    }

    /// The separable Gaussian along the last axis of `(1, 1, H, W)`, zero padded, in bands of rows.
    fn blur_rows(&self, x: &Tensor) -> Result<Tensor> {
        let r = self.kernel.dim(3)? / 2;
        let x = x.pad_with_zeros(3, r, r)?;
        let h = x.dim(2)?;
        let mut out = Vec::with_capacity(h.div_ceil(BLUR_ROWS));
        for y0 in (0..h).step_by(BLUR_ROWS) {
            let n = BLUR_ROWS.min(h - y0);
            out.push(x.narrow(2, y0, n)?.contiguous()?.conv2d(&self.kernel, 0, 1, 1, 1)?);
        }
        Ok(Tensor::cat(&out, 2)?)
    }

    fn blur(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.blur_rows(x)?;
        Ok(self.blur_rows(&x.transpose(2, 3)?.contiguous()?)?.transpose(2, 3)?.contiguous()?)
    }

    /// `image (1, 3, H, W)` in [-1, 1], `sign (1, 1, H, W)` (-1 background, 0 unknown, 1
    /// foreground), `alpha (1, 1, H, W)` → the refined alpha.
    fn forward(&self, image: &Tensor, sign: &Tensor, alpha: &Tensor) -> Result<Tensor> {
        let unknown = sign.eq(0f32)?.to_dtype(DType::F32)?;
        let input = Tensor::cat(&[image, sign, &((alpha * 2.0)? - 1.0)?], 1)?;
        let d = self.residual(&input)?;
        let local = self.blur(&(&unknown * &d)?)?.broadcast_div(&self.blur(&unknown)?.clamp(1e-3f32, f32::MAX)?)?;
        let d = (d - local)?;
        Ok((alpha + (unknown * d)?)?.clamp(0f32, 1f32)?)
    }
}

/// A loaded PixelMatte checkpoint.
pub struct PixelMatte {
    cfg: Config,
    model: Prx,
    refiner: Refiner,
    device: Device,
}

impl PixelMatte {
    /// Load the checkpoint folder `dir` (`config.json`, `model.safetensors`) onto `device`: bf16
    /// on CUDA, f32 elsewhere.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        anyhow::ensure!(cfg.backbone_type == "prx", "PixelMatte: backbone {:?} is not served (PRX only)", cfg.backbone_type);
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(dir.join("model.safetensors"))? };
        let dtype = if device.is_cuda() { DType::BF16 } else { DType::F32 };
        let w = Weights { st, device: device.clone(), dtype };
        let model = Prx::load(&w, &cfg.backbone)?;
        let refiner = Refiner::load(&w, &cfg.refiner)?;
        Ok(Self { cfg, model, refiner, device: device.clone() })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The alpha (`w × h`, 0..1) of `rgb` (`w × h × 3`, 8-bit) inside `trimap` (`w × h`, any
    /// values; see [`normalize_trimap`]). `seed` draws the input noise as `torch.randn` does;
    /// `max_long_side` (0 = none) bounds the network's long side ([`MAX_LONG_SIDE`] in the app).
    pub fn matte(&self, rgb: &[u8], trimap: &[u8], w: usize, h: usize, seed: u64, max_long_side: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(
            w > 0 && h > 0 && rgb.len() == w * h * 3 && trimap.len() == w * h,
            "PixelMatte: a {w}×{h} picture needs RGB and trimap planes of that size"
        );
        let dev = &self.device;
        let tri = normalize_trimap(trimap);
        let p = self.cfg.patch_size;
        let (wh, ww) = working_size(w, h, self.cfg.resolution, p, max_long_side);
        let unit = |v: u8| f32::from(v) / 255.0 * 2.0 - 1.0;

        let small = pil_resize_bilinear(rgb, w, h, 3, ww, wh);
        let mut planar = vec![0f32; 3 * wh * ww];
        for (i, px) in small.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                planar[c * wh * ww + i] = unit(px[c]);
            }
        }
        let image = Tensor::from_vec(planar, (3, wh, ww), dev)?;
        let tri_small: Vec<f32> = pil_resize_nearest(&tri, w, h, ww, wh).into_iter().map(unit).collect();
        let tri_in = Tensor::from_vec(tri_small, (1, wh, ww), dev)?;
        let noise = crate::comfy::torch_randn(seed, 3 * wh * ww).map_err(anyhow::Error::msg)?;
        let noise = (Tensor::from_vec(noise, (3, wh, ww), dev)? * self.cfg.noise_scale)?;

        let dt = self.model.dtype;
        let x0 = self.model.forward(&noise.to_dtype(dt)?, &image.to_dtype(dt)?, &tri_in.to_dtype(dt)?)?;
        let alpha = ((x0.mean(0)? + 1.0)? / 2.0)?.clamp(0f32, 1f32)?;
        let alpha = alpha.flatten_all()?.to_vec1::<f32>()?;
        let alpha = if (wh, ww) == (h, w) {
            alpha
        } else {
            let a = if self.cfg.downscale == "area" && wh >= h && ww >= w {
                torch_resize_area(&alpha, ww, wh, w, h)
            } else {
                torch_resize_bilinear(&alpha, ww, wh, w, h)
            };
            a.into_iter().map(|v| v.clamp(0.0, 1.0)).collect()
        };

        let mut planar = vec![0f32; 3 * w * h];
        for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                planar[c * w * h + i] = unit(px[c]);
            }
        }
        let image = Tensor::from_vec(planar, (1, 3, h, w), dev)?;
        let sign: Vec<f32> = tri
            .iter()
            .map(|t| match *t {
                FOREGROUND => 1.0,
                BACKGROUND => -1.0,
                _ => 0.0,
            })
            .collect();
        let sign = Tensor::from_vec(sign, (1, 1, h, w), dev)?;
        let a = Tensor::from_vec(alpha, (1, 1, h, w), dev)?;
        let refined = self.refiner.forward(&image, &sign, &a)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(refined
            .into_iter()
            .zip(&tri)
            .map(|(a, t)| match *t {
                BACKGROUND => 0.0,
                FOREGROUND => 1.0,
                _ => a,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_working_size_follows_the_reference() {
        // Short side to 1024 on 16-pixel patches, the aspect kept.
        assert_eq!(working_size(1500, 970, 1024, 16, 0), (1024, 1584));
        // The tall crop that failed without a cap, and with the app's.
        assert_eq!(working_size(445, 1085, 1024, 16, 0), (2496, 1024));
        assert_eq!(working_size(445, 1085, 1024, 16, MAX_LONG_SIDE), (2048, 832));
        assert_eq!(working_size(10, 10, 1024, 16, 0), (1024, 1024));
    }

    #[test]
    fn python_rounds_halves_to_even() {
        assert_eq!([0.5, 1.5, 2.5, -0.5, 2.4, 2.6].map(round_half_even), [0.0, 2.0, 2.0, -0.0, 2.0, 3.0]);
    }

    #[test]
    fn a_trimap_snaps_to_three_values() {
        assert_eq!(normalize_trimap(&[0, 10, 11, 128, 244, 245, 255]), vec![0, 0, 128, 128, 128, 255, 255]);
    }

    #[test]
    fn resizes_keep_a_flat_plane_and_their_size() {
        let px = vec![200u8; 7 * 5 * 3];
        assert!(pil_resize_bilinear(&px, 7, 5, 3, 16, 3).iter().all(|v| *v == 200));
        assert_eq!(pil_resize_nearest(&[1, 2, 3, 4], 2, 2, 4, 4), vec![1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]);
        let a = vec![0.25f32; 9 * 4];
        assert!(torch_resize_bilinear(&a, 9, 4, 5, 11).iter().all(|v| (*v - 0.25).abs() < 1e-6));
        assert!(torch_resize_area(&a, 9, 4, 3, 2).iter().all(|v| (*v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn a_tiled_refiner_residual_is_the_whole_ones() -> Result<()> {
        let dev = Device::Cpu;
        let conv = |o: usize, i: usize, dilation: usize| -> Result<Conv> {
            Ok(Conv { w: (Tensor::randn(0f32, 1.0, (o, i, 3, 3), &dev)? / ((i * 9) as f64).sqrt())?, b: (Tensor::randn(0f32, 1.0, o, &dev)? * 0.1)?, dilation })
        };
        let blocks = [1, 2, 4, 8, 1, 2, 4, 8].iter().map(|d| Ok((conv(4, 4, *d)?, conv(4, 4, 1)?))).collect::<Result<Vec<_>>>()?;
        let r = Refiner { stem: conv(4, 5, 1)?, blocks, head: conv(1, 4, 1)?, amplitude: 0.5, kernel: Tensor::ones((1, 1, 1, 3), DType::F32, &dev)? };
        let x = Tensor::randn(0f32, 1.0, (1, 5, 470, 900), &dev)?;
        let (whole, tiled) = (r.residual_whole(&x)?, r.residual(&x)?);
        let err = (whole - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err < 1e-6, "tiles differ by {err}");
        Ok(())
    }

    #[test]
    fn img2seq_and_back_are_inverse() -> Result<()> {
        let x = Tensor::arange(0f32, (3 * 32 * 48) as f32, &Device::Cpu)?.reshape((3, 32, 48))?;
        let s = img2seq(&x, 16)?;
        assert_eq!(s.dims(), &[6, 768]);
        // The first token is channel 0's top-left 16×16 patch, row by row.
        assert_eq!(s.get(0)?.narrow(0, 16, 2)?.to_vec1::<f32>()?, vec![48.0, 49.0]);
        assert_eq!(seq2img(&s, 16, 32, 48)?.flatten_all()?.to_vec1::<f32>()?, x.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }
}
