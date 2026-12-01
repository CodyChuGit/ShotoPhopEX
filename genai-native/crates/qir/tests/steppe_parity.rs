//! Steppe against ComfyUI-Steppe's own `upscale` on tiny random-weight files (both latent spaces,
//! the single-step and the multi-step kind, odd latent sizes that need padding). The fixtures are
//! made outside the repository; set `STEPPE_FIXTURES` to the folder holding
//! `steppe_tiny_{wan_2_1,flux_2}_{single_step,flow}.safetensors` and `steppe_tiny_io.safetensors`.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use qwen_image_rs::steppe::{Options, Space, Steppe};

fn fixture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("STEPPE_FIXTURES")?).join(name);
    p.exists().then_some(p)
}

fn max_rel(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn check(space: &str, kind: &str, opts: Options) {
    let (Some(file), Some(io)) = (fixture(&format!("steppe_tiny_{space}_{kind}.safetensors")), fixture("steppe_tiny_io.safetensors")) else {
        eprintln!("STEPPE_FIXTURES not set or files missing: skipped");
        return;
    };
    let dev = Device::Cpu;
    let s = Steppe::load(&file, &dev, DType::F32).unwrap();
    assert_eq!(s.space(), if space == "wan_2_1" { Space::Wan21 } else { Space::Flux2 });
    assert_eq!(s.info.single_step, kind == "single_step");
    let t = candle_core::safetensors::load(&io, &dev).unwrap();
    let input = &t[&format!("{space}.in")];
    let want = &t[&format!("{space}.{kind}.out")];
    // ComfyUI hands Wan 2.1 latents over raw; the samplers' (and so `upscale`'s) space is normalised.
    let wan = space == "wan_2_1";
    let stats = || {
        let m = Tensor::from_slice(&qwen_image_rs::model::wan_vae::WAN21_MEAN, (1, 16, 1, 1), &dev).unwrap();
        let s = Tensor::from_slice(&qwen_image_rs::model::wan_vae::WAN21_STD, (1, 16, 1, 1), &dev).unwrap();
        (m, s)
    };
    let input = if wan {
        let (m, sd) = stats();
        input.broadcast_sub(&m).unwrap().broadcast_div(&sd).unwrap()
    } else {
        input.clone()
    };
    let mut got = s.upscale(&input, &opts).unwrap();
    if wan {
        let (m, sd) = stats();
        got = got.broadcast_mul(&sd).unwrap().broadcast_add(&m).unwrap();
    }
    assert_eq!(got.dims(), want.dims());
    let err = max_rel(&got, want);
    eprintln!("{space} {kind}: max relative error {err:e}");
    assert!(err < 1e-4, "{space} {kind}: {err}");
}

#[test]
fn wan_single_step_matches_the_reference() {
    check("wan_2_1", "single_step", Options { seed: 7, hff: Some(0.9), ..Default::default() });
}

#[test]
fn wan_flow_matches_the_reference() {
    check("wan_2_1", "flow", Options { seed: 7, hff: Some(0.8), guidance: 2.0, steps: Some(3), shift: Some(2.0), ..Default::default() });
}

#[test]
fn flux2_single_step_matches_the_reference() {
    check("flux_2", "single_step", Options { seed: 7, hff: Some(0.9), ..Default::default() });
}

#[test]
fn flux2_flow_matches_the_reference() {
    check("flux_2", "flow", Options { seed: 7, hff: Some(0.8), guidance: 2.0, steps: Some(3), shift: Some(2.0), ..Default::default() });
}
