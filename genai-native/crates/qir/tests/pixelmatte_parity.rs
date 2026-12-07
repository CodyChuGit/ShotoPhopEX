//! The PixelMatte port against the official `PixelMattePipeline` (White-YC/pixelmatte) run in
//! float32 on a tiny PRX checkpoint with seeded random weights: the whole path, from the
//! Pillow resizes and torch's noise through the transformer, the resize back and the
//! refiner. The fixtures are made outside the repository; set `PIXELMATTE_FIXTURES` to the
//! folder holding `ckpt/` (config.json + model.safetensors) and `io.safetensors`.

use std::path::PathBuf;

use candle_core::Device;
use qwen_image_rs::pixelmatte::PixelMatte;

fn fixtures() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("PIXELMATTE_FIXTURES")?);
    (p.join("ckpt/model.safetensors").exists() && p.join("io.safetensors").exists()).then_some(p)
}

#[test]
fn the_matte_matches_the_reference() {
    let Some(dir) = fixtures() else {
        eprintln!("PIXELMATTE_FIXTURES not set or files missing: skipped");
        return;
    };
    let dev = Device::Cpu;
    let pm = PixelMatte::load(&dir.join("ckpt"), &dev).unwrap();
    let io = candle_core::safetensors::load(dir.join("io.safetensors"), &dev).unwrap();
    for (tag, max_long) in [("a", 0), ("b", 128)] {
        let img = &io[&format!("image_{tag}")];
        let (h, w, _) = img.dims3().unwrap();
        let rgb = img.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let tri = io[&format!("trimap_{tag}")].flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let want = io[&format!("alpha_{tag}")].flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got = pm.matte(&rgb, &tri, w, h, 42, max_long).unwrap();
        assert_eq!(got.len(), want.len());
        let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let unknown = tri.iter().filter(|t| **t > 10 && **t < 245).count();
        let worst = got
            .iter()
            .zip(&want)
            .enumerate()
            .max_by(|a, b| (a.1 .0 - a.1 .1).abs().total_cmp(&(b.1 .0 - b.1 .1).abs()))
            .map(|(i, (a, b))| (i % w, i / w, *a, *b, tri[i]));
        let over = got.iter().zip(&want).filter(|(a, b)| (*a - *b).abs() > 1e-5).count();
        eprintln!("{tag}: {w}x{h}, {unknown} unknown pixels, max abs error {err:e} at {worst:?}, {over} over 1e-5");
        assert!(err < 2e-5, "{tag}: max abs error {err}");
    }
}
