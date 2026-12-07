//! AlphaAnything's alpha branch: a second decoder that reads the Wan 2.1 VAE decoder's features
//! one way (RGB to alpha, never back) and draws the picture's transparency at full size, so an
//! edit model's latent decodes straight to RGBA. Ported from the published architecture
//! (WLuLi/AlphaAnything, `alphaanything/modules/alpha_decoder.py` and
//! `models/qwen_common/vae.py`, Apache-2.0); the weights (`alpha_decoder.safetensors`) are the
//! user's own download.
//!
//! The reference runs 3-D convolutions over one frame with `(1, 3, 3)` kernels; on one frame
//! each is the 2-D convolution of its only temporal tap, as everywhere in [`crate::model::wan_vae`].
//!
//! Shape, from the bottleneck out:
//! - `alpha_init`: 1×1 from `conv1`'s 384 channels, GroupNorm, SiLU, 3×3.
//! - `mid_stage`: a low-rank read (1×1 down to the rank, 3×3 up) of each middle residual block,
//!   added with `gate / √n`; then residual block 0, a cross-attention (alpha queries the RGB
//!   bottleneck), the other residual blocks.
//! - `up_stages`: per decoder up stage, a 3×3 transition when the width changes, a read of each
//!   residual block, residual blocks, and a nearest 2× plus 3×3 where the decoder upsamples.
//! - `ea_score_head`: 3×3, two residual blocks, 3×3 to one score; alpha = sin²(π/2 · u) with
//!   u = clamp((score + 1) / 2, 0, 1) (the "Endpoint-Aware" mapping, exact 0 and 1 reachable).

use crate::model::wan_vae::{DecodeTap, WanVae};
use crate::Result;
use candle_core::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;
use std::path::Path;

/// The prompt AlphaAnything was trained with, before the user's description of the object.
pub const EXTRACTION_PREFIX: &str = "Extract the object described by the text, preserving fine details and transparency:";

/// Bytes of im2col scratch one convolution builds in one go on CUDA: past this it goes in bands
/// of [`CONV_ROWS`] rows (the score head's 3×3 over 128 channels at 1024² would build 2.4 GB).
const CONV_SCRATCH_BYTES: usize = 1 << 30;
const CONV_ROWS: usize = 128;
/// Bytes of f32 attention scores in one go: the bottleneck of a 1024² picture has 16 384 tokens,
/// 8 heads of which would need 8.6 GB of scores at once.
const SCORE_BYTES: usize = 256 << 20;

/// The parts of `adapter_config.json` the weights do not say.
#[derive(Clone, Debug, PartialEq)]
pub struct AlphaConfig {
    /// `vae_alpha_adapter.injection_alpha`; `None` = the rank (scaling 1).
    pub injection_alpha: Option<f64>,
    /// `vae_alpha_adapter.attention_heads`.
    pub attention_heads: usize,
}

impl Default for AlphaConfig {
    fn default() -> Self {
        Self { injection_alpha: None, attention_heads: 8 }
    }
}

/// The adapter bundle's own settings: the DiT LoRA's rank and alpha and the alpha branch's.
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterConfig {
    pub backbone: String,
    pub task: String,
    pub lora_rank: f64,
    pub lora_alpha: f64,
    pub alpha: AlphaConfig,
    /// `inference.num_inference_steps`.
    pub steps: usize,
    /// `inference.guidance_scale` (true CFG).
    pub guidance: f32,
    pub negative: String,
}

impl AdapterConfig {
    /// Parse `adapter_config.json`; missing fields take AlphaAnything's defaults.
    pub fn parse(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or_default().to_string();
        let lora = v.get("lora");
        let num = |o: Option<&serde_json::Value>, k: &str, d: f64| o.and_then(|o| o.get(k)).and_then(|x| x.as_f64()).unwrap_or(d);
        let adapter = v.get("vae_alpha_adapter");
        let inference = v.get("inference");
        let heads = num(adapter, "attention_heads", 8.);
        anyhow::ensure!(heads >= 1. && heads.fract() == 0. && heads <= 64., "attention_heads must be a whole number 1-64, got {heads}");
        let steps = num(inference, "num_inference_steps", 50.);
        anyhow::ensure!(steps >= 1. && steps.fract() == 0. && steps <= 200., "num_inference_steps must be 1-200, got {steps}");
        let (rank, alpha) = (num(lora, "rank", 64.), num(lora, "alpha", 128.));
        anyhow::ensure!(rank > 0. && alpha.is_finite(), "bad LoRA rank/alpha {rank}/{alpha}");
        Ok(Self {
            backbone: s("backbone"),
            task: s("task"),
            lora_rank: rank,
            lora_alpha: alpha,
            alpha: AlphaConfig { injection_alpha: adapter.and_then(|a| a.get("injection_alpha")).and_then(|x| x.as_f64()), attention_heads: heads as usize },
            steps: steps as usize,
            guidance: num(inference, "guidance_scale", 4.) as f32,
            negative: inference.and_then(|i| i.get("negative_prompt")).and_then(|x| x.as_str()).unwrap_or(" ").to_string(),
        })
    }

    /// The strength the DiT LoRA is applied at: PEFT scales its update by `alpha / rank`, which a
    /// plain `lora_A`/`lora_B` file without `.alpha` tensors does not carry.
    pub fn lora_strength(&self) -> f32 {
        (self.lora_alpha / self.lora_rank) as f32
    }
}

/// The bundle's files, as AlphaAnything publishes them (one folder per backbone and task).
pub const LORA_FILE: &str = "pytorch_lora_weights.safetensors";
pub const ALPHA_FILE: &str = "alpha_decoder.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";
/// Folders under the models root searched for a bundle (two levels deep): with the LoRAs, or
/// on its own.
pub const BUNDLE_DIRS: [&str; 2] = ["loras", "alpha_anything"];

/// A bundle folder: its three files and its config.
#[derive(Clone, Debug)]
pub struct Bundle {
    pub dir: std::path::PathBuf,
    pub config: AdapterConfig,
}

impl Bundle {
    pub fn lora(&self) -> std::path::PathBuf {
        self.dir.join(LORA_FILE)
    }
    pub fn alpha(&self) -> std::path::PathBuf {
        self.dir.join(ALPHA_FILE)
    }

    /// The strength to apply the DiT LoRA at: `alpha / rank` from the config when the file has
    /// no `.alpha` tensors (diffusers' `save_lora_weights` writes none), else 1 (the loader then
    /// scales by the file's own alpha).
    pub fn lora_strength(&self) -> Result<f32> {
        let names = crate::steppe::header_names(&self.lora())?;
        Ok(if names.iter().any(|n| n.ends_with(".alpha")) { 1. } else { self.config.lora_strength() })
    }
}

/// The first bundle for `backbone`/`task` (`qwen_image_edit`/`image_to_rgba`) under `root`'s
/// [`BUNDLE_DIRS`], folders in name order, with all three files present.
pub fn find_bundle(root: &Path, backbone: &str, task: &str) -> Option<Bundle> {
    fn walk(dir: &Path, depth: usize, want: &dyn Fn(&Path) -> Option<Bundle>) -> Option<Bundle> {
        if let Some(b) = want(dir) {
            return Some(b);
        }
        if depth == 0 {
            return None;
        }
        let mut subs: Vec<std::path::PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
        subs.sort();
        subs.iter().find_map(|d| walk(d, depth - 1, want))
    }
    let want = |dir: &Path| -> Option<Bundle> {
        if !(dir.join(LORA_FILE).is_file() && dir.join(ALPHA_FILE).is_file()) {
            return None;
        }
        let text = std::fs::read_to_string(dir.join(CONFIG_FILE)).ok()?;
        let config = AdapterConfig::parse(&text).ok()?;
        (config.backbone == backbone && config.task == task).then(|| Bundle { dir: dir.to_path_buf(), config })
    };
    BUNDLE_DIRS.iter().find_map(|d| walk(&root.join(d), 2, &want))
}

fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::silu(x)?)
}

/// A 2-D convolution from a `(O, I, 1, k, k)` or `(O, I, k, k)` weight, padding `k / 2`.
struct Conv {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: usize,
}

impl Conv {
    fn load(vb: VarBuilder) -> Result<Self> {
        let w = vb.get_unchecked("weight")?;
        let w = match w.rank() {
            5 => {
                anyhow::ensure!(w.dim(2)? == 1, "{}: a temporal kernel of {} cannot run on one frame", vb.prefix(), w.dim(2)?);
                w.squeeze(2)?
            }
            4 => w,
            r => anyhow::bail!("{}: convolution weight of rank {r}", vb.prefix()),
        };
        let (_, _, kh, kw) = w.dims4()?;
        anyhow::ensure!(kh == kw && kh % 2 == 1, "{}: kernel {kh}x{kw}", vb.prefix());
        let bias = if vb.contains_tensor("bias") { Some(vb.get_unchecked("bias")?) } else { None };
        Ok(Self { weight: w.contiguous()?, bias, padding: kh / 2 })
    }

    fn out_channels(&self) -> Result<usize> {
        Ok(self.weight.dim(0)?)
    }

    fn in_channels(&self) -> Result<usize> {
        Ok(self.weight.dim(1)?)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let (_, _, k, _) = self.weight.dims4()?;
        let scratch = c.saturating_mul(k * k).saturating_mul(h).saturating_mul(w).saturating_mul(x.dtype().size_in_bytes());
        let y = if x.device().is_cuda() && k > 1 && scratch > CONV_SCRATCH_BYTES && h > CONV_ROWS {
            crate::model::vae::conv_row_tiles(x, &self.weight, self.padding, CONV_ROWS)?
        } else {
            x.conv2d(&self.weight, self.padding, 1, 1, 1)?
        };
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(&b.reshape((1, b.dim(0)?, 1, 1))?)?,
            None => y,
        })
    }
}

/// PyTorch's `GroupNorm` (eps 1e-5) with the reference's group count: the most groups, up to
/// 32, that divide the channels. Statistics in f32.
struct GroupNorm {
    groups: usize,
    weight: Tensor,
    bias: Tensor,
}

fn group_count(channels: usize) -> usize {
    (1..=channels.min(32)).rev().find(|g| channels.is_multiple_of(*g)).unwrap_or(1)
}

impl GroupNorm {
    fn load(vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_unchecked("weight")?.to_dtype(DType::F32)?;
        let bias = vb.get_unchecked("bias")?.to_dtype(DType::F32)?;
        let c = weight.dim(0)?;
        anyhow::ensure!(bias.dim(0)? == c, "{}: GroupNorm weight/bias sizes differ", vb.prefix());
        Ok(Self { groups: group_count(c), weight, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        anyhow::ensure!(c == self.weight.dim(0)?, "GroupNorm over {} channels got {c}", self.weight.dim(0)?);
        let g = x.to_dtype(DType::F32)?.reshape((b, self.groups, (c / self.groups) * h * w))?;
        let mean = g.mean_keepdim(D::Minus1)?;
        let centered = g.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = centered.broadcast_div(&(var + 1e-5)?.sqrt()?)?.reshape((b, c, h, w))?;
        let y = normed.broadcast_mul(&self.weight.reshape((1, c, 1, 1))?)?.broadcast_add(&self.bias.reshape((1, c, 1, 1))?)?;
        Ok(y.to_dtype(x.dtype())?)
    }
}

/// `AlphaResBlock`: `x + conv2(silu(norm2(conv1(silu(norm1(x))))))`.
struct ResBlock {
    norm1: GroupNorm,
    conv1: Conv,
    norm2: GroupNorm,
    conv2: Conv,
}

impl ResBlock {
    fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: GroupNorm::load(vb.pp("norm1"))?,
            conv1: Conv::load(vb.pp("conv1"))?,
            norm2: GroupNorm::load(vb.pp("norm2"))?,
            conv2: Conv::load(vb.pp("conv2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let r = self.conv1.forward(&silu(&self.norm1.forward(x)?)?)?;
        let r = self.conv2.forward(&silu(&self.norm2.forward(&r)?)?)?;
        Ok((x + r)?)
    }
}

/// Blocks `prefix.0`, `prefix.1`, ... while the file has them.
fn res_blocks(vb: &VarBuilder) -> Result<Vec<ResBlock>> {
    let mut out = Vec::new();
    while vb.contains_tensor(&format!("{}.conv1.weight", out.len())) {
        out.push(ResBlock::load(vb.pp(out.len()))?);
    }
    Ok(out)
}

/// `RGBToAlphaLoCon`: `lora_B(lora_A(rgb)) · alpha / rank`.
struct LoCon {
    a: Conv,
    b: Conv,
    scaling: f64,
}

/// One stage's reads of the RGB features: each added with `gate / √n`.
struct Injections {
    reads: Vec<LoCon>,
    scale: f64,
}

impl Injections {
    fn load(vb: VarBuilder, cfg: &AlphaConfig) -> Result<Self> {
        let r = vb.pp("injections");
        let mut reads = Vec::new();
        while r.contains_tensor(&format!("{}.lora_A.weight", reads.len())) {
            let i = r.pp(reads.len());
            let a = Conv::load(i.pp("lora_A"))?;
            let b = Conv::load(i.pp("lora_B"))?;
            let rank = a.out_channels()?;
            anyhow::ensure!(b.in_channels()? == rank, "{}: LoCon rank mismatch", i.prefix());
            reads.push(LoCon { a, b, scaling: cfg.injection_alpha.unwrap_or(rank as f64) / rank as f64 });
        }
        anyhow::ensure!(!reads.is_empty(), "{}: no RGB injections", vb.prefix());
        let gate = vb.get_unchecked("injection_gate")?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        anyhow::ensure!(gate.len() == 1 && gate[0].is_finite(), "{}: injection_gate must be one finite number", vb.prefix());
        let scale = gate[0] as f64 / (reads.len() as f64).sqrt();
        Ok(Self { reads, scale })
    }

    fn inject(&self, alpha: &Tensor, rgb: &Tensor, index: usize) -> Result<Tensor> {
        let read =
            self.reads.get(index).ok_or_else(|| anyhow::anyhow!("alpha branch has {} RGB reads here, the decoder showed read {index}", self.reads.len()))?;
        let contrib = read.b.forward(&read.a.forward(rgb)?)?;
        Ok((alpha + (contrib * (read.scaling * self.scale))?)?)
    }
}

/// `RGBToAlphaCrossAttention`: alpha queries, RGB keys and values, one way, added back.
struct CrossAttention {
    alpha_norm: GroupNorm,
    rgb_norm: GroupNorm,
    q: Conv,
    k: Conv,
    v: Conv,
    out: Conv,
    heads: usize,
}

impl CrossAttention {
    fn load(vb: VarBuilder, heads: usize) -> Result<Self> {
        let s = Self {
            alpha_norm: GroupNorm::load(vb.pp("alpha_norm"))?,
            rgb_norm: GroupNorm::load(vb.pp("rgb_norm"))?,
            q: Conv::load(vb.pp("to_q"))?,
            k: Conv::load(vb.pp("to_k"))?,
            v: Conv::load(vb.pp("to_v"))?,
            out: Conv::load(vb.pp("to_out"))?,
            heads,
        };
        anyhow::ensure!(s.q.out_channels()?.is_multiple_of(heads), "{}: {} channels in {heads} heads", vb.prefix(), s.q.out_channels()?);
        Ok(s)
    }

    /// `(B, C, H, W)` to `(B·heads, HW, C/heads)`.
    fn tokens(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let d = c / self.heads;
        Ok(x.flatten_from(2)?.transpose(1, 2)?.reshape((b, h * w, self.heads, d))?.transpose(1, 2)?.reshape((b * self.heads, h * w, d))?.contiguous()?)
    }

    fn forward(&self, alpha: &Tensor, rgb: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = alpha.dims4()?;
        anyhow::ensure!(rgb.dim(2)? == h && rgb.dim(3)? == w, "cross-attention wants the RGB bottleneck at the alpha size");
        let q = self.tokens(&self.q.forward(&self.alpha_norm.forward(alpha)?)?)?.to_dtype(DType::F32)?;
        let normed = self.rgb_norm.forward(rgb)?;
        let k = self.tokens(&self.k.forward(&normed)?)?.to_dtype(DType::F32)?;
        let v = self.tokens(&self.v.forward(&normed)?)?;
        let d = c / self.heads;
        let n = h * w;
        let kt = k.t()?.contiguous()?;
        let rows = (SCORE_BYTES / (b * self.heads * n * 4).max(1)).max(1);
        let attend = |q: &Tensor| -> Result<Tensor> {
            let scores = (q.matmul(&kt)? / (d as f64).sqrt())?;
            let p = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
            Ok(p.matmul(&v)?)
        };
        let o = if rows >= n {
            attend(&q)?
        } else {
            let mut parts = Vec::with_capacity(n.div_ceil(rows));
            let mut r = 0;
            while r < n {
                let len = rows.min(n - r);
                parts.push(attend(&q.narrow(1, r, len)?)?);
                r += len;
            }
            Tensor::cat(&parts, 1)?
        };
        // (B·heads, HW, d) back to (B, C, H, W).
        let o = o.reshape((b, self.heads, n, d))?.transpose(1, 2)?.reshape((b, n, c))?.transpose(1, 2)?.reshape((b, c, h, w))?.contiguous()?;
        Ok((alpha + self.out.forward(&o)?)?)
    }
}

/// `AlphaMidStage` or `AlphaDecoderStage`.
struct Stage {
    transition: Option<Conv>,
    injections: Injections,
    blocks: Vec<ResBlock>,
    cross: Option<CrossAttention>,
    upsample: Option<Conv>,
}

impl Stage {
    fn load(vb: VarBuilder, cfg: &AlphaConfig, mid: bool) -> Result<Self> {
        let s = Self {
            transition: if vb.contains_tensor("transition.weight") { Some(Conv::load(vb.pp("transition"))?) } else { None },
            injections: Injections::load(vb.clone(), cfg)?,
            blocks: res_blocks(&vb.pp("blocks"))?,
            cross: if mid { Some(CrossAttention::load(vb.pp("cross_attention"), cfg.attention_heads)?) } else { None },
            upsample: if vb.contains_tensor("upsample.conv.weight") { Some(Conv::load(vb.pp("upsample").pp("conv"))?) } else { None },
        };
        anyhow::ensure!(!mid || !s.blocks.is_empty(), "{}: the middle stage needs a residual block", vb.prefix());
        Ok(s)
    }

    fn reads(&self) -> usize {
        self.injections.reads.len()
    }

    /// The mid stage's `finish`: block 0, the cross-attention, the rest; an up stage's: blocks.
    fn finish(&self, alpha: Tensor, rgb: &Tensor) -> Result<Tensor> {
        let mut a = alpha;
        for (i, block) in self.blocks.iter().enumerate() {
            a = block.forward(&a)?;
            if i == 0 {
                if let Some(c) = &self.cross {
                    a = c.forward(&a, rgb)?;
                }
            }
        }
        Ok(a)
    }

    /// The decoder upsampled to `(h, w)`: nearest (the decoder's sizes are exact doubles, where
    /// nearest and PyTorch's `nearest-exact` agree), then the 3×3.
    fn upsample(&self, alpha: Tensor, h: usize, w: usize) -> Result<Tensor> {
        match &self.upsample {
            Some(conv) => {
                let (_, _, ah, aw) = alpha.dims4()?;
                anyhow::ensure!(h == 2 * ah && w == 2 * aw, "alpha upsample from {ah}x{aw} to {h}x{w} is not a double");
                conv.forward(&alpha.upsample_nearest2d(h, w)?)
            }
            None => Ok(alpha),
        }
    }
}

/// `EAScoreHead`.
struct ScoreHead {
    input: Conv,
    blocks: Vec<ResBlock>,
    output: Conv,
}

/// The raw score to alpha in `[0, 1]`: sin²(π/2 · clamp((s + 1) / 2, 0, 1)), in f32.
pub fn score_to_alpha(score: &Tensor) -> Result<Tensor> {
    let u = ((score.to_dtype(DType::F32)? + 1.)? * 0.5)?.clamp(0f32, 1f32)?;
    Ok((u * std::f64::consts::FRAC_PI_2)?.sin()?.sqr()?)
}

/// The alpha branch, its weights in the VAE's dtype on the VAE's device.
pub struct AlphaDecoder {
    init: (Conv, GroupNorm, Conv),
    mid: Stage,
    ups: Vec<Stage>,
    head: ScoreHead,
}

impl AlphaDecoder {
    /// From `alpha_decoder.safetensors`'s root (AlphaAnything's own key names).
    pub fn load(vb: VarBuilder, cfg: &AlphaConfig) -> Result<Self> {
        let i = vb.pp("alpha_init");
        let init = (Conv::load(i.pp("proj"))?, GroupNorm::load(i.pp("norm"))?, Conv::load(i.pp("spatial"))?);
        let mid = Stage::load(vb.pp("mid_stage"), cfg, true)?;
        let u = vb.pp("up_stages");
        let mut ups = Vec::new();
        while u.contains_tensor(&format!("{}.injection_gate", ups.len())) {
            ups.push(Stage::load(u.pp(ups.len()), cfg, false)?);
        }
        anyhow::ensure!(ups.len() == 4, "the Wan 2.1 decoder has 4 up stages, the alpha branch {}", ups.len());
        let h = vb.pp("ea_score_head");
        let head = ScoreHead { input: Conv::load(h.pp("input"))?, blocks: res_blocks(&h.pp("blocks"))?, output: Conv::load(h.pp("output"))? };
        anyhow::ensure!(head.output.out_channels()? == 1, "the score head must end in one channel");
        Ok(Self { init, mid, ups, head })
    }

    /// Load `alpha_decoder.safetensors` (and, beside it, `adapter_config.json` when present) for
    /// `vae`'s device and dtype.
    pub fn load_file(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = match path.parent().map(|d| d.join("adapter_config.json")) {
            Some(c) if c.is_file() => AdapterConfig::parse(&std::fs::read_to_string(c)?)?.alpha,
            _ => AlphaConfig::default(),
        };
        let file = crate::layered_files::TensorFile::open(path)?;
        Self::load(file.builder("", dtype, device)?, &cfg)
    }

    /// Decode a raw (VAE-space) latent `(1, 16, h, w)` to the picture `(1, 3, 8h, 8w)` (f32,
    /// unclamped, as [`WanVae::decode`]) and its alpha `(1, 1, 8h, 8w)` in `[0, 1]`.
    pub fn decode_rgba(&self, vae: &WanVae, z: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut alpha: Option<Tensor> = None;
        let rgb = vae.decode_tapped(z, &mut |tap, x| {
            let take = |a: &mut Option<Tensor>| a.take().ok_or_else(|| anyhow::anyhow!("alpha branch read {tap:?} before conv1"));
            alpha = Some(match tap {
                DecodeTap::ConvIn => {
                    let (proj, norm, spatial) = &self.init;
                    spatial.forward(&silu(&norm.forward(&proj.forward(x)?)?)?)?
                }
                DecodeTap::Mid(i) => {
                    let a = self.mid.injections.inject(&take(&mut alpha)?, x, i)?;
                    if i + 1 == self.mid.reads() {
                        self.mid.finish(a, x)?
                    } else {
                        a
                    }
                }
                DecodeTap::Up { stage, res } => {
                    let s = self.ups.get(stage).ok_or_else(|| anyhow::anyhow!("no alpha stage {stage}"))?;
                    let mut a = take(&mut alpha)?;
                    if res == 0 {
                        if let Some(t) = &s.transition {
                            a = t.forward(&a)?;
                        }
                    }
                    let a = s.injections.inject(&a, x, res)?;
                    if res + 1 == s.reads() {
                        s.finish(a, x)?
                    } else {
                        a
                    }
                }
                DecodeTap::UpSampled { stage } => {
                    let s = self.ups.get(stage).ok_or_else(|| anyhow::anyhow!("no alpha stage {stage}"))?;
                    let (_, _, h, w) = x.dims4()?;
                    s.upsample(take(&mut alpha)?, h, w)?
                }
            });
            Ok(())
        })?;
        let a = alpha.ok_or_else(|| anyhow::anyhow!("the decoder showed no features"))?;
        let mut s = self.head.input.forward(&a)?;
        for block in &self.head.blocks {
            s = block.forward(&s)?;
        }
        let score = self.head.output.forward(&s)?;
        anyhow::ensure!(score.dims()[2..] == rgb.dims()[2..], "alpha {:?} and picture {:?} sizes differ", score.dims(), rgb.dims());
        Ok((rgb, score_to_alpha(&score)?))
    }
}

/// `(1, 3, H, W)` in `[-1, 1]` and `(1, 1, H, W)` alpha in `[0, 1]` to straight RGBA8.
pub fn to_rgba_u8(rgb: &Tensor, alpha: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    let rgb = ((rgb.to_dtype(DType::F32)?.clamp(-1f32, 1f32)? + 1.)? * 0.5)?;
    let a = alpha.to_dtype(DType::F32)?.clamp(0f32, 1f32)?;
    let rgba = Tensor::cat(&[&rgb, &a], 1)?.squeeze(0)?.permute((1, 2, 0))?;
    let (h, w, _) = rgba.dims3()?;
    let bytes = (rgba * 255.)?.round()?.to_dtype(DType::U8)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?;
    Ok((w, h, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_follow_the_reference() {
        assert_eq!(group_count(256), 32);
        assert_eq!(group_count(96), 32);
        assert_eq!(group_count(384), 32);
        assert_eq!(group_count(1), 1);
        assert_eq!(group_count(30), 30);
        assert_eq!(group_count(50), 25);
    }

    #[test]
    fn endpoint_aware_alpha_reaches_both_ends() -> Result<()> {
        let s = Tensor::new(&[-3f32, -1., 0., 1., 4.], &Device::Cpu)?;
        let a = score_to_alpha(&s)?.to_vec1::<f32>()?;
        assert_eq!(a[0], 0.);
        assert_eq!(a[1], 0.);
        assert!((a[2] - 0.5).abs() < 1e-6);
        assert!((a[3] - 1.).abs() < 1e-6 && (a[4] - 1.).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn adapter_config_defaults_and_strength() -> Result<()> {
        let c = AdapterConfig::parse(
            r#"{"backbone":"qwen_image_edit","task":"image_to_rgba","lora":{"rank":64,"alpha":128},"vae_alpha_adapter":{"attention_heads":8},"inference":{"num_inference_steps":50,"guidance_scale":4.0,"negative_prompt":" "}}"#,
        )?;
        assert_eq!(c.lora_strength(), 2.);
        assert_eq!(c.alpha, AlphaConfig { injection_alpha: None, attention_heads: 8 });
        assert_eq!((c.steps, c.guidance, c.negative.as_str()), (50, 4., " "));
        let d = AdapterConfig::parse("{}")?;
        assert_eq!((d.lora_strength(), d.steps), (2., 50));
        assert!(AdapterConfig::parse(r#"{"vae_alpha_adapter":{"attention_heads":0}}"#).is_err());
        Ok(())
    }

    #[test]
    fn group_norm_matches_hand_computation() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::new(&[1f32, 2., 3., 4., 10., 20., 30., 40.], &dev)?.reshape((1, 2, 2, 2))?;
        let n = GroupNorm { groups: 2, weight: Tensor::new(&[1f32, 2.], &dev)?, bias: Tensor::new(&[0f32, 1.], &dev)? };
        let y = n.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        let sd = (1.25f32 + 1e-5).sqrt();
        assert!((y[0] - (-1.5 / sd)).abs() < 1e-5);
        let sd2 = (125f32 + 1e-5).sqrt();
        assert!((y[7] - (2. * 15. / sd2 + 1.)).abs() < 1e-4);
        Ok(())
    }
}
