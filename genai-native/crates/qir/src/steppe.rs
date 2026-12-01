//! Steppe: a generative 2× latent upscaler (TensorForger's ComfyUI-Steppe, MIT; see NOTICE). A
//! small window transformer turns a finished latent into the latent of the same picture at twice
//! the size, decoded straight by the model's own VAE: no second sampling pass and no prompt.
//!
//! Two latent spaces, one network shape each (the files say which in their metadata):
//! - **Wan 2.1** (Krea 2, Qwen-Image 2.1, Qwen Edit): 16 channels at 1/8, the samplers' normalised
//!   space `(z − mean) / std`, which is Steppe's own.
//! - **FLUX.2** (MOSS-Image, FLUX.2 Klein): the samplers' 2×2-packed, batch-normalised latent of
//!   128 channels at 1/16, which Steppe unpacks to 32 channels at 1/8 (no statistics) and packs
//!   back.
//!
//! Images only (the Wan files also upscale video frame rate; one frame skips that path). The
//! single-step students run one network pass; the multi-step "base" files run Euler steps of the
//! residual flow with guidance on the sharpness input (`hff`).
//!
//! A pipeline asks [`apply`] for the upscaled latent just before its VAE decode; the engine sets
//! the upscaler for one request with [`with_upscaler`], so nothing outlives the request.

use std::cell::RefCell;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Module, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Linear, VarBuilder};
use serde::Deserialize;

use crate::Result;

const WINDOW: usize = 8;
const FREQUENCY_DIM: usize = 256;
const SIGMA_SCALE: f64 = 1000.0;
const HFF_SCALE: f64 = 1000.0;
const GUIDANCE_SCALE: f64 = 500.0;
const MAX_NORM_GROUPS: usize = 32;
const EPS: f64 = 1e-6;

/// Wan 2.1's per-channel residual scale for a spatial 2× (`RESIDUAL_STD_SPATIAL`).
const WAN_RESIDUAL_STD: [f32; 16] = [0.129, 0.221, 0.170, 0.153, 0.334, 0.249, 0.156, 0.212, 0.141, 0.161, 0.131, 0.228, 0.207, 0.338, 0.140, 0.214];
/// The multi-step files' recommended steps and sigma shift per space.
const WAN_SAMPLER: (usize, f64) = (20, 4.0);
const FLUX_SAMPLER: (usize, f64) = (30, 2.0);

/// The latent space a Steppe file upscales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    /// Wan 2.1 VAE latents (Krea 2, Qwen-Image): `(1, 16, h, w)`, sampler-normalised.
    Wan21,
    /// FLUX.2 VAE latents (MOSS-Image, Klein): `(1, 128, h, w)`, packed and batch-normalised.
    Flux2,
}

impl Space {
    fn channels(self) -> usize {
        match self {
            Space::Wan21 => 16,
            Space::Flux2 => 32,
        }
    }
}

/// How to upscale (ComfyUI-Steppe's `UpscaleSettings`, images only).
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Target sharpness in `[0, 1]`; `None` lets the model choose.
    pub hff: Option<f32>,
    /// Distilled guidance (single step) or CFG on the sharpness (multi step); 1 = none.
    pub guidance: f32,
    /// The multi-step files' negative sharpness; `None` = the null embedding.
    pub negative_hff: Option<f32>,
    /// Multi-step files only; `None` = the file's recommended values.
    pub steps: Option<usize>,
    pub shift: Option<f64>,
    /// The noise's seed (`torch.manual_seed`, as the node does).
    pub seed: u64,
    /// 2× passes in a row: 1 = 2×, 2 = 4×.
    pub passes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { hff: Some(0.9), guidance: 1.0, negative_hff: None, steps: None, shift: None, seed: 0, passes: 1 }
    }
}

/// `steppe.model_config` of a file. Defaults are the released 200M networks'.
#[derive(Debug, Clone, Deserialize)]
struct Config {
    #[serde(default = "default_width")]
    width: usize,
    #[serde(default = "default_depth")]
    depth: usize,
    #[serde(default = "default_head_dim")]
    head_dim: usize,
    #[serde(default)]
    mlp_hidden: Option<usize>,
    #[serde(default = "default_condition_dim")]
    condition_dim: usize,
    #[serde(default = "default_source_width")]
    source_encoder_width: usize,
    #[serde(default = "default_source_blocks")]
    source_encoder_blocks: usize,
    /// FLUX.2 files carry their residual scale; Wan's is fixed.
    #[serde(default)]
    residual_std: Option<Vec<f32>>,
    /// A research feature the released networks leave off (0).
    #[serde(default)]
    base_mlp_hidden: Option<usize>,
}

fn default_width() -> usize {
    1024
}
fn default_depth() -> usize {
    24
}
fn default_head_dim() -> usize {
    64
}
fn default_condition_dim() -> usize {
    512
}
fn default_source_width() -> usize {
    512
}
fn default_source_blocks() -> usize {
    2
}

/// What a Steppe file says about itself (its safetensors metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInfo {
    pub space: Space,
    /// A single-step student (`single_step`) rather than a multi-step flow model.
    pub single_step: bool,
    pub name: String,
}

/// The safetensors header's `__metadata__` (bounded read; no tensors touched).
/// A safetensors file's JSON header, read alone (at most 64 MiB).
fn read_header(path: &Path) -> Result<serde_json::Value> {
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let n = u64::from_le_bytes(len);
    anyhow::ensure!(n > 0 && n < 64 << 20 && n <= f.metadata()?.len().saturating_sub(8), "{}: not a safetensors file", path.display());
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header)?;
    Ok(serde_json::from_slice(&header)?)
}

/// The tensor names of a safetensors file, from its header alone.
pub(crate) fn header_names(path: &Path) -> Result<Vec<String>> {
    let v = read_header(path)?;
    Ok(v.as_object().map(|o| o.keys().filter(|k| *k != "__metadata__").cloned().collect()).unwrap_or_default())
}

fn read_metadata(path: &Path) -> Result<std::collections::HashMap<String, String>> {
    let v = read_header(path)?;
    let mut out = std::collections::HashMap::new();
    if let Some(m) = v.get("__metadata__").and_then(|m| m.as_object()) {
        for (k, v) in m {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(out)
}

/// The space, kind and network config of a Steppe file; an error names what is missing. Latent
/// translators (another source space) are refused: this module upscales.
fn parse_info(path: &Path, meta: &std::collections::HashMap<String, String>) -> Result<(FileInfo, Config)> {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let (space, kind, config) = if meta.contains_key("steppe.format") {
        anyhow::ensure!(
            meta.get("steppe.source_latent_space").is_none_or(|s| s.is_empty()),
            "{} is a Steppe latent translator, not an upscaler",
            path.display()
        );
        let space = meta.get("steppe.latent_space").map(String::as_str).unwrap_or_default().to_string();
        let kind = meta.get("steppe.kind").cloned().unwrap_or_default();
        let config = meta.get("steppe.model_config").cloned().unwrap_or_else(|| "{}".into());
        (space, kind, config)
    } else if let Some(config) = meta.get("model_config") {
        // The research code's files: `vae` + `architecture`.
        let vae = meta.get("vae").cloned().unwrap_or_default();
        let arch = meta.get("architecture").cloned().unwrap_or_else(|| if vae == "wan_2_1" { "WanUpscalerTransformer".into() } else { String::new() });
        let (space, kind) = match arch.as_str() {
            "WanUpscalerTransformer" => ("wan_2_1", "flow"),
            "WanStudentTransformer" => ("wan_2_1", "single_step"),
            "FluxUpscalerTransformer" => ("flux_2", "flow"),
            "FluxStudentTransformer" => ("flux_2", "single_step"),
            other => anyhow::bail!("{}: {other:?} is not a Steppe upscaler", path.display()),
        };
        anyhow::ensure!(vae == space, "{}: architecture {arch} on a {vae} VAE", path.display());
        (space.to_string(), kind.to_string(), config.clone())
    } else {
        anyhow::bail!("{} is not a Steppe model file (no Steppe metadata)", path.display());
    };
    let space = match space.as_str() {
        "wan_2_1" => Space::Wan21,
        "flux_2" => Space::Flux2,
        other => anyhow::bail!("{}: latent space {other:?} is not one Steppe upscales here", path.display()),
    };
    let single_step = match kind.as_str() {
        "single_step" => true,
        "flow" => false,
        other => anyhow::bail!("{}: unknown Steppe model kind {other:?}", path.display()),
    };
    let config: Config = serde_json::from_str(&config)?;
    anyhow::ensure!(config.base_mlp_hidden.unwrap_or(0) == 0, "{}: base_mlp_hidden is not supported", path.display());
    anyhow::ensure!(
        config.width > 0 && config.head_dim > 0 && config.width.is_multiple_of(config.head_dim),
        "{}: width {} / head_dim {}",
        path.display(),
        config.width,
        config.head_dim
    );
    anyhow::ensure!(config.depth <= 256 && config.width <= 1 << 14, "{}: config out of range", path.display());
    let name = meta.get("steppe.name").cloned().unwrap_or(stem);
    Ok((FileInfo { space, single_step, name }, config))
}

/// The space and kind of a Steppe file from its header alone (the model folder's index).
pub fn probe(path: &Path) -> Result<FileInfo> {
    let meta = read_metadata(path)?;
    Ok(parse_info(path, &meta)?.0)
}

/// `nn.GroupNorm` with the largest group count ≤ 32 dividing `channels`.
fn group_norm(channels: usize, vb: VarBuilder) -> Result<GroupNorm> {
    let mut groups = MAX_NORM_GROUPS.min(channels).max(1);
    while !channels.is_multiple_of(groups) {
        groups -= 1;
    }
    Ok(candle_nn::group_norm(groups, channels, EPS, vb)?)
}

fn conv(i: usize, o: usize, k: usize, vb: VarBuilder) -> Result<Conv2d> {
    let cfg = Conv2dConfig { padding: k / 2, ..Default::default() };
    Ok(candle_nn::conv2d(i, o, k, cfg, vb)?)
}

/// `Linear → SiLU → Linear` from 256 frequencies (`make_projection`).
struct Projection {
    a: Linear,
    b: Linear,
}

impl Projection {
    fn load(input: usize, dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { a: candle_nn::linear(input, dim, vb.pp("0"))?, b: candle_nn::linear(dim, dim, vb.pp("2"))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.b.forward(&candle_nn::ops::silu(&self.a.forward(x)?)?)?)
    }
}

/// `[sin, cos]` of `value · scale · 10000^(−k/128)`, `(1, 256)` f32.
fn sinusoidal(value: f64, scale: f64, dev: &Device) -> Result<Tensor> {
    let half = FREQUENCY_DIM / 2;
    let mut out = vec![0f32; FREQUENCY_DIM];
    for k in 0..half {
        let f = (-(10000f64.ln()) * k as f64 / half as f64).exp() as f32;
        let a = (value as f32) * (scale as f32) * f;
        out[k] = a.sin();
        out[half + k] = a.cos();
    }
    Ok(Tensor::from_vec(out, (1, FREQUENCY_DIM), dev)?)
}

/// `torch.finfo(dtype).eps`, what `functional.rms_norm` uses without an `eps`.
fn finfo_eps(dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => 0.0078125,
        DType::F16 => 0.0009765625,
        DType::F64 => f64::EPSILON,
        _ => f32::EPSILON as f64,
    }
}

/// RMS over the last axis, no weight, computed in f32, back in `x`'s dtype.
fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let ms = x32.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x32.broadcast_div(&(ms + eps)?.sqrt()?)?.to_dtype(dt)?)
}

/// LayerNorm over the last axis without an affine, in f32.
fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let dt = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let mean = x32.mean_keepdim(D::Minus1)?;
    let c = x32.broadcast_sub(&mean)?;
    let var = c.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(c.broadcast_div(&(var + EPS)?.sqrt()?)?.to_dtype(dt)?)
}

/// `RMSNorm(head_dim, eps=1e-6)` with its weight, in f32.
fn rms_weighted(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let dt = x.dtype();
    let y = rms(&x.to_dtype(DType::F32)?, EPS)?;
    Ok(y.broadcast_mul(&w.to_dtype(DType::F32)?)?.to_dtype(dt)?)
}

/// Bilinear 2× (`align_corners=False`) of `(N, C, h, w)`: even outputs ¾ the cell and ¼ the one
/// before, odd ¾ and ¼ the one after, edges replicated (PyTorch's clamp).
pub fn bilinear2x(x: &Tensor) -> Result<Tensor> {
    fn axis(x: &Tensor, dim: usize) -> Result<Tensor> {
        let n = x.dim(dim)?;
        let prev = if n > 1 { Tensor::cat(&[&x.narrow(dim, 0, 1)?, &x.narrow(dim, 0, n - 1)?], dim)? } else { x.clone() };
        let next = if n > 1 { Tensor::cat(&[&x.narrow(dim, 1, n - 1)?, &x.narrow(dim, n - 1, 1)?], dim)? } else { x.clone() };
        let even = ((x * 0.75)? + (prev * 0.25)?)?;
        let odd = ((x * 0.75)? + (next * 0.25)?)?;
        // Interleave along `dim`: stack after it, then merge the two axes.
        let mut shape = x.dims().to_vec();
        let both = Tensor::stack(&[&even, &odd], dim + 1)?;
        shape[dim] = 2 * n;
        Ok(both.reshape(shape)?)
    }
    let dt = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    Ok(axis(&axis(&x32, 2)?, 3)?.to_dtype(dt)?)
}

/// `pixel_shuffle(x, 2)`: `(N, 4C, h, w)` → `(N, C, 2h, 2w)`.
fn pixel_shuffle2(x: &Tensor) -> Result<Tensor> {
    let (n, c4, h, w) = x.dims4()?;
    let c = c4 / 4;
    Ok(x.reshape((n, c, 2, 2, h, w))?.permute((0, 1, 4, 2, 5, 3))?.contiguous()?.reshape((n, c, 2 * h, 2 * w))?)
}

/// `torch.roll` of `(H, W, D)` by `s` on both spatial axes (positive moves toward the end).
fn roll2(x: &Tensor, s: isize) -> Result<Tensor> {
    fn one(x: &Tensor, dim: usize, s: isize) -> Result<Tensor> {
        let n = x.dim(dim)? as isize;
        let k = s.rem_euclid(n) as usize;
        if k == 0 {
            return Ok(x.clone());
        }
        let n = n as usize;
        Ok(Tensor::cat(&[&x.narrow(dim, n - k, k)?, &x.narrow(dim, 0, n - k)?], dim)?)
    }
    one(&one(x, 0, s)?, 1, s)
}

/// `(H, W, D)` → `(windows, 64, D)`, row-major windows.
fn partition(x: &Tensor) -> Result<Tensor> {
    let (h, w, d) = x.dims3()?;
    let (r, c) = (h / WINDOW, w / WINDOW);
    Ok(x.reshape((r, WINDOW, c, WINDOW, d))?.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((r * c, WINDOW * WINDOW, d))?)
}

/// The inverse of [`partition`].
fn merge(x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let d = x.dim(2)?;
    let (r, c) = (h / WINDOW, w / WINDOW);
    Ok(x.reshape((r, c, WINDOW, WINDOW, d))?.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((h, w, d))?)
}

/// The Swin mask of the shifted windows as an additive bias, `(windows, 1, 64, 64)` f32: 0 where
/// two tokens share an original region, −∞ elsewhere.
fn shift_mask(h: usize, w: usize, shift: usize, dev: &Device) -> Result<Tensor> {
    let band = |i: usize, n: usize| -> u32 {
        if i < n - WINDOW {
            0
        } else if i < n - shift {
            1
        } else {
            2
        }
    };
    let (r, c) = (h / WINDOW, w / WINDOW);
    let t = WINDOW * WINDOW;
    let mut out = vec![0f32; r * c * t * t];
    for wr in 0..r {
        for wc in 0..c {
            let label = |p: usize| band(wr * WINDOW + p / WINDOW, h) * 3 + band(wc * WINDOW + p % WINDOW, w);
            let base = (wr * c + wc) * t * t;
            for p in 0..t {
                let lp = label(p);
                for q in 0..t {
                    if label(q) != lp {
                        out[base + p * t + q] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
    Ok(Tensor::from_vec(out, (r * c, 1, t, t), dev)?)
}

/// `relative_index` of the window: `(Δi + 7) · 15 + (Δj + 7)` for every token pair.
fn relative_index(dev: &Device) -> Result<Tensor> {
    let t = WINDOW * WINDOW;
    let mut idx = Vec::with_capacity(t * t);
    for p in 0..t {
        for q in 0..t {
            let di = (p / WINDOW) as i64 - (q / WINDOW) as i64 + WINDOW as i64 - 1;
            let dj = (p % WINDOW) as i64 - (q % WINDOW) as i64 + WINDOW as i64 - 1;
            idx.push((di * (2 * WINDOW as i64 - 1) + dj) as u32);
        }
    }
    Ok(Tensor::from_vec(idx, t * t, dev)?)
}

/// The conditioning: RMS-normalised sum of the sigma, sharpness and (students) guidance
/// embeddings.
struct Conditioning {
    sigma: Projection,
    hff: Projection,
    null_hff: Tensor,
    guidance: Option<Projection>,
}

impl Conditioning {
    fn load(dim: usize, guided: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            sigma: Projection::load(FREQUENCY_DIM, dim, vb.pp("sigma_projection"))?,
            hff: Projection::load(FREQUENCY_DIM, dim, vb.pp("hff_projection"))?,
            null_hff: vb.get(dim, "null_hff")?,
            guidance: if guided { Some(Projection::load(FREQUENCY_DIM, dim, vb.pp("guidance_projection"))?) } else { None },
        })
    }

    fn forward(&self, sigma: f64, hff: Option<f32>, guidance: f64, dt: DType, dev: &Device) -> Result<Tensor> {
        let mut c = self.sigma.forward(&sinusoidal(sigma, SIGMA_SCALE, dev)?.to_dtype(dt)?)?;
        let h = match hff {
            Some(v) => self.hff.forward(&sinusoidal(f64::from(v), HFF_SCALE, dev)?.to_dtype(dt)?)?,
            None => self.null_hff.to_dtype(dt)?.unsqueeze(0)?,
        };
        c = (c + h)?;
        if let Some(g) = &self.guidance {
            c = (c + g.forward(&sinusoidal(guidance - 1.0, GUIDANCE_SCALE, dev)?.to_dtype(dt)?)?)?;
        }
        rms(&c, finfo_eps(dt))
    }
}

struct ResBlock {
    n1: GroupNorm,
    c1: Conv2d,
    n2: GroupNorm,
    c2: Conv2d,
}

impl ResBlock {
    fn load(ch: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            n1: group_norm(ch, vb.pp("norm_first"))?,
            c1: conv(ch, ch, 3, vb.pp("conv_first"))?,
            n2: group_norm(ch, vb.pp("norm_second"))?,
            c2: conv(ch, ch, 3, vb.pp("conv_second"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.c1.forward(&candle_nn::ops::silu(&self.n1.forward(x)?)?)?;
        Ok((x + self.c2.forward(&candle_nn::ops::silu(&self.n2.forward(&h)?)?)?)?)
    }
}

/// The learned 2× of the source latent to the transformer's width.
struct SourceEncoder {
    input: Conv2d,
    blocks: Vec<ResBlock>,
    norm: GroupNorm,
    up: Conv2d,
    output: Conv2d,
}

impl SourceEncoder {
    fn load(space: Space, latent: usize, width: usize, out: usize, blocks: usize, vb: VarBuilder) -> Result<Self> {
        let (norm, up) = match space {
            Space::Wan21 => ("spatial_norm", "spatial_upsample"),
            Space::Flux2 => ("upsample_norm", "upsample"),
        };
        Ok(Self {
            input: conv(latent, width, 3, vb.pp("input_conv"))?,
            blocks: (0..blocks).map(|i| ResBlock::load(width, vb.pp("blocks").pp(i.to_string()))).collect::<Result<_>>()?,
            norm: group_norm(width, vb.pp(norm))?,
            up: conv(width, 4 * width, 3, vb.pp(up))?,
            output: conv(width, out, 1, vb.pp("output"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.input.forward(x)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        let h = pixel_shuffle2(&self.up.forward(&candle_nn::ops::silu(&self.norm.forward(&h)?)?)?)?;
        Ok(self.output.forward(&h)?)
    }
}

struct Block {
    /// 9 chunks (Wan: attention, temporal, feed-forward) or 6 (FLUX.2).
    chunks: usize,
    modulation: Linear,
    qkv: Linear,
    attn_out: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    /// `(heads, 64, 64)`, gathered once at load.
    bias: Tensor,
    heads: usize,
    head_dim: usize,
    shift: usize,
    ff_in: Linear,
    ff_conv: Conv2d,
    ff_out: Linear,
}

impl Block {
    fn load(space: Space, c: &Config, mlp: usize, shifted: bool, rel: &Tensor, vb: VarBuilder) -> Result<Self> {
        let dim = c.width;
        let heads = dim / c.head_dim;
        let (chunks, qkv, out) = match space {
            Space::Wan21 => (9, "spatial_qkv", "spatial_output"),
            Space::Flux2 => (6, "qkv", "attention_output"),
        };
        let table = vb.get((heads, (2 * WINDOW - 1) * (2 * WINDOW - 1)), "relative_bias")?;
        let t = WINDOW * WINDOW;
        let bias = table.to_dtype(DType::F32)?.index_select(rel, 1)?.reshape((heads, t, t))?;
        let ff_cfg = Conv2dConfig { padding: 1, groups: mlp, ..Default::default() };
        Ok(Self {
            chunks,
            modulation: candle_nn::linear(c.condition_dim, chunks * dim, vb.pp("modulation").pp("1"))?,
            qkv: candle_nn::linear(dim, 3 * dim, vb.pp(qkv))?,
            attn_out: candle_nn::linear(dim, dim, vb.pp(out))?,
            q_norm: vb.get(c.head_dim, "query_norm.weight")?,
            k_norm: vb.get(c.head_dim, "key_norm.weight")?,
            bias,
            heads,
            head_dim: c.head_dim,
            shift: if shifted { WINDOW / 2 } else { 0 },
            ff_in: candle_nn::linear(dim, mlp, vb.pp("feed_forward_input"))?,
            ff_conv: candle_nn::conv2d(mlp, mlp, 3, ff_cfg, vb.pp("feed_forward_conv"))?,
            ff_out: candle_nn::linear(mlp, dim, vb.pp("feed_forward_output"))?,
        })
    }

    /// (Shifted) window attention of `(H, W, D)`.
    fn attention(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (h, w, d) = x.dims3()?;
        let x = if self.shift > 0 { roll2(x, -(self.shift as isize))? } else { x.clone() };
        let win = partition(&self.qkv.forward(&x)?)?; // (nw, 64, 3D)
        let (nw, t, _) = win.dims3()?;
        let qkv = win.reshape((nw, t, 3, self.heads, self.head_dim))?.permute((2, 0, 3, 1, 4))?; // (3, nw, heads, t, hd)
        let q = rms_weighted(&qkv.i(0)?.contiguous()?, &self.q_norm)?.to_dtype(DType::F32)?;
        let k = rms_weighted(&qkv.i(1)?.contiguous()?, &self.k_norm)?.to_dtype(DType::F32)?;
        let v = qkv.i(2)?.contiguous()?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut s = (q.matmul(&k.t()?)? * scale)?.broadcast_add(&self.bias.unsqueeze(0)?)?;
        if self.shift > 0 {
            s = s.broadcast_add(mask)?;
        }
        let p = candle_nn::ops::softmax_last_dim(&s)?.to_dtype(v.dtype())?;
        let o = p.matmul(&v)?.permute((0, 2, 1, 3))?.contiguous()?.reshape((nw, t, d))?;
        let o = merge(&self.attn_out.forward(&o)?, h, w)?;
        if self.shift > 0 {
            roll2(&o, self.shift as isize)
        } else {
            Ok(o)
        }
    }

    fn feed_forward(&self, x: &Tensor) -> Result<Tensor> {
        let hid = self.ff_in.forward(x)?.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?; // (1, F, H, W)
        let hid = self.ff_conv.forward(&hid)?.squeeze(0)?.permute((1, 2, 0))?.contiguous()?;
        Ok(self.ff_out.forward(&hid.gelu()?)?)
    }

    fn forward(&self, x: &Tensor, cond: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let m = self.modulation.forward(&candle_nn::ops::silu(cond)?)?.squeeze(0)?.chunk(self.chunks, 0)?;
        // Wan: attention (0..3), temporal (3..6, one frame skips it), feed-forward (6..9).
        let f = if self.chunks == 9 { 6 } else { 3 };
        let modulate =
            |x: &Tensor, shift: &Tensor, scale: &Tensor| -> Result<Tensor> { Ok(layer_norm(x)?.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?) };
        let a = self.attention(&modulate(x, &m[0], &m[1])?, mask)?;
        let x = (x + a.broadcast_mul(&m[2])?)?;
        let ff = self.feed_forward(&modulate(&x, &m[f], &m[f + 1])?)?;
        Ok((x + ff.broadcast_mul(&m[f + 2])?)?)
    }
}

/// One Steppe network.
struct Net {
    latent: usize,
    conditioning: Conditioning,
    /// Wan only: the frame index's embedding (frame 0 for a picture).
    frame: Option<Projection>,
    input: Conv2d,
    source: SourceEncoder,
    blocks: Vec<Block>,
    out_mod: Linear,
    output: Linear,
    residual_std: Vec<f32>,
}

impl Net {
    fn load(space: Space, single_step: bool, c: &Config, vb: VarBuilder) -> Result<Self> {
        let latent = space.channels();
        let dim = c.width;
        let mlp = c.mlp_hidden.unwrap_or(4 * dim);
        let rel = relative_index(vb.device())?;
        let residual_std = match (space, &c.residual_std) {
            (Space::Wan21, _) => WAN_RESIDUAL_STD.to_vec(),
            (Space::Flux2, Some(s)) if s.len() == latent => s.clone(),
            (Space::Flux2, Some(s)) => anyhow::bail!("residual_std has {} entries, {latent} wanted", s.len()),
            (Space::Flux2, None) => vec![1.0; latent],
        };
        Ok(Self {
            latent,
            conditioning: Conditioning::load(c.condition_dim, single_step, vb.pp("conditioning"))?,
            frame: match space {
                Space::Wan21 => Some(Projection::load(FREQUENCY_DIM, dim, vb.pp("frame_projection"))?),
                Space::Flux2 => None,
            },
            input: conv(2 * latent, dim, 3, vb.pp("input_conv"))?,
            source: SourceEncoder::load(space, latent, c.source_encoder_width, dim, c.source_encoder_blocks, vb.pp("source_encoder"))?,
            blocks: (0..c.depth).map(|i| Block::load(space, c, mlp, i % 2 == 1, &rel, vb.pp("blocks").pp(i.to_string()))).collect::<Result<_>>()?,
            out_mod: candle_nn::linear(c.condition_dim, 2 * dim, vb.pp("output_modulation").pp("1"))?,
            output: candle_nn::linear(dim, latent, vb.pp("output"))?,
            residual_std,
        })
    }

    /// The velocity `(1, C, H, W)` for the noisy residual at `sigma` and the source `(1, C, H/2, W/2)`.
    fn forward(&self, noisy: &Tensor, sigma: f64, source: &Tensor, hff: Option<f32>, guidance: f64) -> Result<Tensor> {
        let (_, c, h, w) = noisy.dims4()?;
        let dt = noisy.dtype();
        let dev = noisy.device();
        let cond = self.conditioning.forward(sigma, hff, guidance, dt, dev)?;
        let stacked = Tensor::cat(&[noisy, &bilinear2x(source)?], 1)?;
        let mut f = (self.input.forward(&stacked)? + self.source.forward(source)?)?; // (1, D, H, W)
        if let Some(frame) = &self.frame {
            let e = frame.forward(&sinusoidal(0.0, 1.0, dev)?.to_dtype(dt)?)?; // (1, D)
            f = f.broadcast_add(&e.unsqueeze(2)?.unsqueeze(3)?)?;
        }
        let mut x = f.squeeze(0)?.permute((1, 2, 0))?.contiguous()?; // (H, W, D)
        let mask = shift_mask(h, w, WINDOW / 2, dev)?;
        for b in &self.blocks {
            x = b.forward(&x, &cond, &mask)?;
        }
        let m = self.out_mod.forward(&candle_nn::ops::silu(&cond)?)?.squeeze(0)?.chunk(2, 0)?;
        let x = layer_norm(&x)?.broadcast_mul(&(&m[1] + 1.0)?)?.broadcast_add(&m[0])?;
        let v = self.output.forward(&x)?; // (H, W, C)
        debug_assert_eq!(v.dim(2)?, c);
        Ok(v.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?)
    }

    /// `bilinear(source) + residual_std · residual`, f32.
    fn output_from_residual(&self, residual: &Tensor, source: &Tensor) -> Result<Tensor> {
        let dev = residual.device();
        let std = Tensor::from_slice(&self.residual_std, (1, self.latent, 1, 1), dev)?;
        Ok(bilinear2x(&source.to_dtype(DType::F32)?)?.broadcast_add(&residual.to_dtype(DType::F32)?.broadcast_mul(&std)?)?)
    }
}

/// A loaded Steppe upscaler.
pub struct Steppe {
    pub info: FileInfo,
    net: Net,
    dtype: DType,
    device: Device,
}

impl Steppe {
    /// Loads a Steppe file onto `device` in `dtype` (bf16 on a GPU; f32 on the CPU).
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let meta = read_metadata(path)?;
        let (info, config) = parse_info(path, &meta)?;
        // SAFETY: the file is mapped read-only for the load; candle copies the tensors out.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        let net = Net::load(info.space, info.single_step, &config, vb)?;
        Ok(Self { info, net, dtype, device: device.clone() })
    }

    /// [`Steppe::load`] in bf16 on a GPU, f32 on the CPU.
    pub fn load_for(path: &Path, device: &Device) -> Result<Self> {
        let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
        Self::load(path, device, dtype)
    }

    /// From tensors already in memory (tests).
    pub fn from_varbuilder(info: FileInfo, config_json: &str, vb: VarBuilder, dtype: DType) -> Result<Self> {
        let config: Config = serde_json::from_str(config_json)?;
        let device = vb.device().clone();
        let net = Net::load(info.space, info.single_step, &config, vb)?;
        Ok(Self { info, net, dtype, device })
    }

    pub fn space(&self) -> Space {
        self.info.space
    }

    /// One 2× of a Steppe-space latent `(1, C, h, w)` (f32 back): replicate-padded to whole
    /// windows, the residual sampled (one step, or Euler steps), cropped.
    fn upscale_once(&self, src: &Tensor, opts: &Options, seed: u64) -> Result<Tensor> {
        let (_, c, h, w) = src.dims4()?;
        // The target grid in whole 8-windows: the source in multiples of 4 (bottom and right edges replicated).
        let pad = |n: usize| (WINDOW / 2 - n % (WINDOW / 2)) % (WINDOW / 2);
        let (ph, pw) = (pad(h), pad(w));
        let mut s = src.to_device(&self.device)?.to_dtype(DType::F32)?;
        if ph > 0 {
            s = Tensor::cat(&[&s, &s.narrow(2, h - 1, 1)?.repeat((1, 1, ph, 1))?], 2)?;
        }
        if pw > 0 {
            s = Tensor::cat(&[&s, &s.narrow(3, w - 1, 1)?.repeat((1, 1, 1, pw))?], 3)?;
        }
        let (hh, ww) = (2 * (h + ph), 2 * (w + pw));
        let noise = crate::comfy::torch_randn(seed, c * hh * ww).map_err(anyhow::Error::msg)?;
        let noise = Tensor::from_vec(noise, (1, c, hh, ww), &self.device)?;
        let source = s.to_dtype(self.dtype)?;
        let residual = if self.info.single_step {
            let v = self.net.forward(&noise.to_dtype(self.dtype)?, 1.0, &source, opts.hff, f64::from(opts.guidance))?;
            (noise - v.to_dtype(DType::F32)?)?
        } else {
            let (steps, shift) = match self.info.space {
                Space::Wan21 => WAN_SAMPLER,
                Space::Flux2 => FLUX_SAMPLER,
            };
            let steps = opts.steps.unwrap_or(steps).clamp(1, 200);
            let shift = opts.shift.unwrap_or(shift);
            let sig = |i: usize| {
                let t = 1.0 - i as f64 / steps as f64;
                shift * t / (1.0 + (shift - 1.0) * t)
            };
            let guided = opts.guidance != 1.0;
            let mut x = noise;
            for i in 0..steps {
                let (cur, next) = (sig(i), sig(i + 1));
                let xin = x.to_dtype(self.dtype)?;
                let mut v = self.net.forward(&xin, cur, &source, opts.hff, 1.0)?.to_dtype(DType::F32)?;
                if guided {
                    let n = self.net.forward(&xin, cur, &source, opts.negative_hff, 1.0)?.to_dtype(DType::F32)?;
                    v = (&n + ((v - &n)? * f64::from(opts.guidance))?)?;
                }
                x = (x + (v * (next - cur))?)?;
            }
            x
        };
        let out = self.net.output_from_residual(&residual, &s)?;
        Ok(out.narrow(2, 0, 2 * h)?.narrow(3, 0, 2 * w)?)
    }

    /// The sampler's latent at `2^passes` × the size, in the same layout and dtype as given:
    /// Wan 2.1 `(1, 16, h, w)` normalised; FLUX.2 `(1, 128, h, w)` packed and batch-normalised.
    pub fn upscale(&self, z: &Tensor, opts: &Options) -> Result<Tensor> {
        let dt = z.dtype();
        let dev = z.device().clone();
        let (b, c, h, w) = z.dims4()?;
        anyhow::ensure!(b == 1, "Steppe upscales one latent at a time ({b} given)");
        let mut x = match self.info.space {
            Space::Wan21 => {
                anyhow::ensure!(c == 16, "a Wan 2.1 Steppe file needs 16-channel latents ({c} given)");
                z.clone()
            }
            Space::Flux2 => {
                anyhow::ensure!(c == 128, "a FLUX.2 Steppe file needs packed 128-channel latents ({c} given)");
                z.reshape((1, 32, 2, 2, h, w))?.permute((0, 1, 4, 2, 5, 3))?.contiguous()?.reshape((1, 32, 2 * h, 2 * w))?
            }
        };
        for pass in 0..opts.passes.clamp(1, 2) {
            x = self.upscale_once(&x, opts, opts.seed.wrapping_add(pass as u64))?;
        }
        if self.info.space == Space::Flux2 {
            let (_, c, h, w) = x.dims4()?;
            x = x.reshape((1, c, h / 2, 2, w / 2, 2))?.permute((0, 1, 3, 5, 2, 4))?.contiguous()?.reshape((1, c * 4, h / 2, w / 2))?;
        }
        Ok(x.to_device(&dev)?.to_dtype(dt)?)
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<(Arc<Steppe>, Options)>> = const { RefCell::new(None) };
}

/// Runs `f` with `upscaler` active for the pipelines' decodes on this thread ([`apply`]), and
/// clears it after, whatever `f` returns.
pub fn with_upscaler<R>(upscaler: Option<(Arc<Steppe>, Options)>, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<(Arc<Steppe>, Options)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            let old = self.0.take();
            ACTIVE.with(|a| *a.borrow_mut() = old);
        }
    }
    let old = ACTIVE.with(|a| std::mem::replace(&mut *a.borrow_mut(), upscaler));
    let _reset = Reset(old);
    f()
}

/// Whether an upscaler for `space` is active on this thread.
pub fn active_for(space: Space) -> bool {
    ACTIVE.with(|a| a.borrow().as_ref().is_some_and(|(s, _)| s.space() == space))
}

/// The latent a pipeline decodes: `z` upscaled by the active upscaler when it serves `space`,
/// else `z` unchanged.
pub fn apply(space: Space, z: &Tensor) -> Result<Tensor> {
    let active = ACTIVE.with(|a| a.borrow().clone());
    match active {
        Some((s, opts)) if s.space() == space => {
            let t0 = std::time::Instant::now();
            let out = s.upscale(z, &opts)?;
            tracing::info!(file = %s.info.name, passes = opts.passes, from = ?z.dims(), to = ?out.dims(), seconds = t0.elapsed().as_secs_f32(), "steppe upscale");
            Ok(out)
        }
        Some((s, _)) => {
            tracing::warn!(file = %s.info.name, ?space, "steppe file serves another latent space; decoding at the sampled size");
            Ok(z.clone())
        }
        None => Ok(z.clone()),
    }
}

/// Output pixels above which an upscaled latent is decoded in tiles.
pub const TILE_ABOVE_PIXELS: usize = 2048 * 2048;

/// Decodes `z` `(1, C, h, w)` with `decode` (latent → `(1, 3, scale·h, scale·w)` f32) in
/// overlapping tiles of `tile` latent cells, feathered linearly across the `overlap`, so a 4×
/// picture never needs the whole decoder's activations at once (ComfyUI's tiled decode).
pub fn decode_tiled(z: &Tensor, scale: usize, tile: usize, overlap: usize, decode: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let (_, _, h, w) = z.dims4()?;
    anyhow::ensure!(tile > 2 * overlap && overlap > 0, "tile {tile} must exceed twice the overlap {overlap}");
    if h <= tile && w <= tile {
        return decode(z);
    }
    let starts = |n: usize| -> Vec<usize> {
        if n <= tile {
            return vec![0];
        }
        let step = tile - overlap;
        let mut v: Vec<usize> = (0..).map(|i| i * step).take_while(|&s| s + tile < n).collect();
        v.push(n - tile);
        v
    };
    // One axis's feather for a tile at `s` of length `len` (pixels): ramps over the overlap on
    // the sides that have a neighbour.
    let ramp = |s: usize, len: usize, n: usize| -> Vec<f32> {
        let o = (overlap * scale) as f32;
        (0..len * scale)
            .map(|i| {
                let i = i as f32 + 0.5;
                let lo = if s == 0 { 1.0 } else { (i / o).min(1.0) };
                let hi = if s + len >= n { 1.0 } else { (((len * scale) as f32 - i) / o).min(1.0) };
                lo.min(hi)
            })
            .collect()
    };
    let dev = z.device();
    let mut out = Tensor::zeros((1, 3, h * scale, w * scale), DType::F32, dev)?;
    let mut weight = Tensor::zeros((1, 1, h * scale, w * scale), DType::F32, dev)?;
    for &y in &starts(h) {
        for &x in &starts(w) {
            let (th, tw) = (tile.min(h), tile.min(w));
            let img = decode(&z.narrow(2, y, th)?.narrow(3, x, tw)?)?.to_dtype(DType::F32)?;
            let wy = Tensor::from_vec(ramp(y, th, h), (1, 1, th * scale, 1), dev)?;
            let wx = Tensor::from_vec(ramp(x, tw, w), (1, 1, 1, tw * scale), dev)?;
            let m = wy.broadcast_mul(&wx)?;
            let ranges_img = [0..1, 0..3, y * scale..(y + th) * scale, x * scale..(x + tw) * scale];
            let ranges_w = [0..1, 0..1, y * scale..(y + th) * scale, x * scale..(x + tw) * scale];
            let cur = out.i((.., .., y * scale..(y + th) * scale, x * scale..(x + tw) * scale))?;
            out = out.slice_assign(&ranges_img, &(cur + img.broadcast_mul(&m)?)?)?;
            let cw = weight.i((.., .., y * scale..(y + th) * scale, x * scale..(x + tw) * scale))?;
            weight = weight.slice_assign(&ranges_w, &(cw + m)?)?;
        }
    }
    Ok(out.broadcast_div(&weight.clamp(1e-6, f32::MAX)?)?)
}

/// The decode at the end of a pipeline: `z` through the active upscaler for `space` ([`apply`]),
/// then `decode` (whole, or in tiles of `tile` cells once the picture passes
/// [`TILE_ABOVE_PIXELS`]); `scale` is pixels per latent cell of `z`'s layout.
pub fn decode_upscaled(space: Space, z: &Tensor, scale: usize, tile: usize, decode: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if !active_for(space) {
        return decode(z);
    }
    let up = apply(space, z)?;
    let (_, _, h, w) = up.dims4()?;
    if h * w * scale * scale > TILE_ABOVE_PIXELS {
        decode_tiled(&up, scale, tile, (tile / 8).max(1), decode)
    } else {
        decode(&up)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_matches_pytorch_on_a_ramp() -> Result<()> {
        // torch.nn.functional.interpolate([[0, 1, 2]], scale_factor=2, mode="bilinear") on one row:
        // 0, 0.25, 0.75, 1.25, 1.75, 2.
        let x = Tensor::from_vec(vec![0f32, 1.0, 2.0], (1, 1, 1, 3), &Device::Cpu)?;
        let y = bilinear2x(&x)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y.len(), 12);
        assert_eq!(&y[..6], &[0.0, 0.25, 0.75, 1.25, 1.75, 2.0]);
        assert_eq!(&y[6..], &y[..6]);
        Ok(())
    }

    #[test]
    fn roll_and_windows_round_trip() -> Result<()> {
        let x = Tensor::arange(0f32, 16.0 * 16.0 * 2.0, &Device::Cpu)?.reshape((16, 16, 2))?;
        assert_eq!(merge(&partition(&x)?, 16, 16)?.to_vec3::<f32>()?, x.to_vec3::<f32>()?);
        assert_eq!(roll2(&roll2(&x, -4)?, 4)?.to_vec3::<f32>()?, x.to_vec3::<f32>()?);
        // torch.roll(x, -4) puts row 4 first.
        assert_eq!(roll2(&x, -4)?.i((0, 0, 0))?.to_scalar::<f32>()?, x.i((4, 4, 0))?.to_scalar::<f32>()?);
        Ok(())
    }

    #[test]
    fn the_shift_mask_only_splits_the_edge_windows() -> Result<()> {
        let m = shift_mask(16, 16, 4, &Device::Cpu)?; // 4 windows
        let blocked = |w: usize| -> Result<usize> { Ok(m.i(w)?.flatten_all()?.to_vec1::<f32>()?.iter().filter(|v| v.is_infinite()).count()) };
        assert_eq!(blocked(0)?, 0, "the top-left window sees one region");
        assert!(blocked(3)? > 0, "the bottom-right window wraps around");
        Ok(())
    }

    #[test]
    fn metadata_names_the_space_and_kind() -> Result<()> {
        let mut m = std::collections::HashMap::new();
        m.insert("steppe.format".to_string(), "1".to_string());
        m.insert("steppe.latent_space".to_string(), "flux_2".to_string());
        m.insert("steppe.kind".to_string(), "single_step".to_string());
        m.insert("steppe.model_config".to_string(), r#"{"width": 768, "depth": 18}"#.to_string());
        let (info, cfg) = parse_info(Path::new("steppe_flux_2_200M_1step.safetensors"), &m)?;
        assert_eq!(info.space, Space::Flux2);
        assert!(info.single_step);
        assert_eq!((cfg.width, cfg.depth), (768, 18));
        m.insert("steppe.source_latent_space".to_string(), "h3_image".to_string());
        assert!(parse_info(Path::new("x.safetensors"), &m).is_err(), "a translator is refused");
        Ok(())
    }

    /// A decoder that only stretches its latent (each cell a `scale`² block) decodes the same in
    /// tiles as whole: the feathering adds up to one everywhere.
    #[test]
    fn tiles_blend_back_to_the_whole_decode() -> Result<()> {
        let scale = 4;
        let decode = |z: &Tensor| -> Result<Tensor> {
            let (_, _, h, w) = z.dims4()?;
            let z3 = z.narrow(1, 0, 3)?;
            Ok(z3.upsample_nearest2d(h * scale, w * scale)?)
        };
        let z = Tensor::randn(0f32, 1.0, (1, 4, 37, 29), &Device::Cpu)?;
        let whole = decode(&z)?;
        let tiled = decode_tiled(&z, scale, 16, 2, &decode)?;
        let diff = (whole - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "{diff}");
        Ok(())
    }

    #[test]
    fn nothing_active_decodes_as_sampled() -> Result<()> {
        let z = Tensor::zeros((1, 16, 4, 4), DType::F32, &Device::Cpu)?;
        assert_eq!(apply(Space::Wan21, &z)?.dims(), &[1, 16, 4, 4]);
        Ok(())
    }
}
