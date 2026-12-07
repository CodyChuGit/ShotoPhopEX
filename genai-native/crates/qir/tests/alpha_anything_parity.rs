//! The AlphaAnything alpha branch against AlphaAnything's own `decode_rgba` (diffusers'
//! `AutoencoderKLQwenImage` plus `BlockTriangularAlphaDecoder`) on seeded random weights at full
//! width and a small, non-square latent. The fixtures are made outside the repository; set
//! `ALPHA_ANYTHING_FIXTURES` to the folder holding `alpha_vae.safetensors` (the VAE decoder in
//! ComfyUI's Wan layout), `alpha_decoder.safetensors` and `alpha_io.safetensors`.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use qwen_image_rs::alpha_anything::{AlphaConfig, AlphaDecoder};
use qwen_image_rs::model::wan_vae::WanVae;

fn fixture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("ALPHA_ANYTHING_FIXTURES")?).join(name);
    p.exists().then_some(p)
}

fn max_rel(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn alpha_branch_matches_the_reference() {
    let (Some(vae_file), Some(alpha_file), Some(io)) =
        (fixture("alpha_vae.safetensors"), fixture("alpha_decoder.safetensors"), fixture("alpha_io.safetensors"))
    else {
        eprintln!("ALPHA_ANYTHING_FIXTURES not set or files missing: skipped");
        return;
    };
    let dev = Device::Cpu;
    let vae = WanVae::load(qwen_image_rs::layered_files::TensorFile::open(&vae_file).unwrap().builder("", DType::F32, &dev).unwrap()).unwrap();
    let alpha = AlphaDecoder::load(
        qwen_image_rs::layered_files::TensorFile::open(&alpha_file).unwrap().builder("", DType::F32, &dev).unwrap(),
        &AlphaConfig::default(),
    )
    .unwrap();
    let t = candle_core::safetensors::load(&io, &dev).unwrap();
    // The reference takes the sampler's normalised latent and denormalises with the VAE's stats.
    let z = vae.denormalize(&t["latent"]).unwrap();
    let plain = vae.decode(&z).unwrap();
    let (rgb, a) = alpha.decode_rgba(&vae, &z).unwrap();
    assert_eq!(rgb.dims(), t["rgb"].dims());
    assert_eq!(a.dims(), t["alpha"].dims());
    let tapped = max_rel(&rgb, &plain);
    assert_eq!(tapped, 0., "tapping the decoder changed the picture");
    let (e_rgb, e_alpha) = (max_rel(&rgb, &t["rgb"]), max_rel(&a, &t["alpha"]));
    eprintln!("rgb max relative error {e_rgb:e}, alpha {e_alpha:e}");
    assert!(e_rgb < 1e-4, "rgb {e_rgb}");
    assert!(e_alpha < 1e-4, "alpha {e_alpha}");
}
