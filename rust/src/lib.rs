//! Native Emacs dynamic module for local ONNX NSFW image detection and obscuring.
//!
//! Author: Tim Lee <hwiorn@gmail.com>
//! License: GPL-3.0-or-later

use emacs::{defun, Env, Value};

emacs::plugin_is_GPL_compatible!();

const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod core_impl {
    use std::io::Cursor;
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    use anyhow::{anyhow, Context, Result};
    use image::imageops::FilterType;
    use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage};
    use tract_onnx::prelude::*;

    const MODEL_IMAGE_SIZE: u32 = 224;

    type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

    struct LoadedModel {
        path: String,
        plan: RunnableModel,
    }

    static MODEL_STATE: OnceLock<Mutex<Option<LoadedModel>>> = OnceLock::new();

    fn model_mutex() -> &'static Mutex<Option<LoadedModel>> {
        MODEL_STATE.get_or_init(|| Mutex::new(None))
    }

    /// Load (or reload if path changed) the quantized ViT ONNX model into memory.
    pub fn load_model_from_path(model_path: &str) -> Result<()> {
        let mut guard = model_mutex()
            .lock()
            .map_err(|_| anyhow!("Failed to acquire model lock"))?;

        if let Some(ref existing) = *guard {
            if existing.path == model_path {
                return Ok(());
            }
        }

        if !Path::new(model_path).exists() {
            return Err(anyhow!("ONNX model file not found: {}", model_path));
        }

        let onnx = tract_onnx::onnx().with_ignore_output_shapes(true);
        let mut proto = onnx
            .proto_model_for_path(model_path)
            .map_err(|e| anyhow!("Failed to read ONNX protobuf at {}: {:#}", model_path, e))?;
        if let Some(ref mut graph) = proto.graph {
            graph.value_info.clear();
        }
        let model = onnx
            .model_for_proto_model(&proto)
            .map_err(|e| anyhow!("Failed to parse ONNX model at {}: {:#}", model_path, e))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(
                    f32::datum_type(),
                    tvec!(1, 3, MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize),
                ),
            )
            .map_err(|e| anyhow!("Failed to set ONNX input shape: {:#}", e))?
            .into_optimized()
            .map_err(|e| anyhow!("Failed to optimize ONNX model: {:#}", e))?
            .into_runnable()
            .map_err(|e| anyhow!("Failed to build runnable ONNX plan: {:#}", e))?;

        *guard = Some(LoadedModel {
            path: model_path.to_string(),
            plan: model,
        });
        Ok(())
    }

    pub fn is_model_loaded() -> bool {
        model_mutex()
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    #[derive(Debug, Clone, Copy)]
    pub struct ClassificationResult {
        pub normal: f64,
        pub nsfw: f64,
        pub width: u32,
        pub height: u32,
    }

    pub fn preprocess_image(img: &DynamicImage) -> Tensor {
        let resized = img
            .resize_exact(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, FilterType::Triangle)
            .to_rgb8();

        let (w, h) = (MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize);
        let mut data = vec![0f32; 3 * h * w];
        let plane_size = h * w;

        for (y, row) in resized.rows().enumerate() {
            let row_offset = y * w;
            for (x, pixel) in row.enumerate() {
                let idx = row_offset + x;
                // Falconsai/nsfw_image_detection ViTFeatureExtractor:
                // rescale_factor = 1/255, mean = 0.5, std = 0.5 => pixel / 127.5 - 1.0
                data[idx] = (pixel[0] as f32 / 127.5) - 1.0;
                data[plane_size + idx] = (pixel[1] as f32 / 127.5) - 1.0;
                data[2 * plane_size + idx] = (pixel[2] as f32 / 127.5) - 1.0;
            }
        }

        Tensor::from_shape(&[1, 3, h, w], &data).expect("valid NCHW tensor shape")
    }

    pub fn softmax_two(logits: &[f32]) -> Result<(f64, f64)> {
        if logits.len() < 2 {
            return Err(anyhow!(
                "Unexpected ONNX output size: expected >= 2 logits, got {}",
                logits.len()
            ));
        }
        let a = logits[0] as f64;
        let b = logits[1] as f64;
        let max_val = a.max(b);
        let exp_a = (a - max_val).exp();
        let exp_b = (b - max_val).exp();
        let sum = exp_a + exp_b;
        Ok((exp_a / sum, exp_b / sum))
    }

    pub fn classify_dynamic_image(img: &DynamicImage) -> Result<ClassificationResult> {
        let (width, height) = img.dimensions();
        let input = preprocess_image(img);

        let guard = model_mutex()
            .lock()
            .map_err(|_| anyhow!("Failed to acquire model lock"))?;
        let loaded = guard.as_ref().ok_or_else(|| {
            anyhow!("ONNX model is not loaded. Call image-nsfw-core-load-model first")
        })?;

        let outputs = loaded
            .plan
            .run(tvec!(input.into()))
            .context("ONNX inference failed")?;

        let output = outputs[0]
            .to_array_view::<f32>()
            .context("Failed to read f32 logits from ONNX output")?;
        let logits: Vec<f32> = output.iter().copied().collect();
        let (normal, nsfw) = softmax_two(&logits)?;

        Ok(ClassificationResult {
            normal,
            nsfw,
            width,
            height,
        })
    }

    pub fn classify_bytes(bytes: &[u8]) -> Result<ClassificationResult> {
        let img = image::load_from_memory(bytes).context("Failed to decode image bytes")?;
        classify_dynamic_image(&img)
    }

    pub fn classify_file(path: &str) -> Result<ClassificationResult> {
        let img = image::open(path).with_context(|| format!("Failed to open image: {}", path))?;
        classify_dynamic_image(&img)
    }

    /// Apply obscuring filter ("blur", "pixelate", or "solid") and encode as PNG bytes.
    pub fn obscure_dynamic_image(img: &DynamicImage, style: &str, strength: f32) -> Result<Vec<u8>> {
        let strength = strength.clamp(1.0, 200.0);
        let obscured: DynamicImage = match style {
            "pixelate" => {
                let (w, h) = img.dimensions();
                let block = (strength as u32).max(2);
                let small_w = (w / block).max(1);
                let small_h = (h / block).max(1);
                let down = img.resize_exact(small_w, small_h, FilterType::Triangle);
                down.resize_exact(w, h, FilterType::Nearest)
            }
            "solid" => {
                let (w, h) = img.dimensions();
                let fill = Rgba([32, 32, 36, 255]);
                DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, fill))
            }
            _ => {
                let (w, h) = img.dimensions();
                if w > 512 || h > 512 {
                    let scale = 512.0 / (w.max(h) as f32);
                    let sw = ((w as f32) * scale).round().max(1.0) as u32;
                    let sh = ((h as f32) * scale).round().max(1.0) as u32;
                    let scaled_sigma = (strength * scale).max(2.0);
                    let blurred = img
                        .resize_exact(sw, sh, FilterType::Triangle)
                        .blur(scaled_sigma);
                    blurred.resize_exact(w, h, FilterType::Triangle)
                } else {
                    img.blur(strength)
                }
            }
        };

        let mut out = Cursor::new(Vec::new());
        obscured
            .write_to(&mut out, ImageFormat::Png)
            .context("Failed to encode obscured PNG image")?;
        Ok(out.into_inner())
    }

    pub fn obscure_bytes(bytes: &[u8], style: &str, strength: f32) -> Result<Vec<u8>> {
        let img = image::load_from_memory(bytes).context("Failed to decode image bytes")?;
        obscure_dynamic_image(&img, style, strength)
    }

    pub fn obscure_file(path: &str, style: &str, strength: f32) -> Result<Vec<u8>> {
        let img = image::open(path).with_context(|| format!("Failed to open image: {}", path))?;
        obscure_dynamic_image(&img, style, strength)
    }

    const B64_TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn base64_encode(input: &[u8]) -> String {
        let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(B64_TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((triple >> 12) & 0x3F) as usize] as char);
            if chunk.len() > 1 {
                out.push(B64_TABLE[((triple >> 6) & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(B64_TABLE[(triple & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(input.len() * 3 / 4);
        let mut buf: u32 = 0;
        let mut bits: u8 = 0;

        for byte in input.bytes() {
            let val = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => break,
                b'\n' | b'\r' | b' ' | b'\t' => continue,
                _ => return Err(anyhow!("Invalid base64 byte: {}", byte)),
            };
            buf = (buf << 6) | (val as u32);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xFF) as u8);
            }
        }
        Ok(out)
    }
}

fn value_to_bytes<'e>(env: &'e Env, data: Value<'e>) -> emacs::Result<Vec<u8>> {
    let b64: String = env
        .call("base64-encode-string", (data, true))?
        .into_rust()?;
    Ok(core_impl::base64_decode(&b64)?)
}

fn bytes_to_unibyte_value<'e>(env: &'e Env, bytes: &[u8]) -> emacs::Result<Value<'e>> {
    let b64 = core_impl::base64_encode(bytes);
    env.call("base64-decode-string", (b64,))
}

fn classification_to_lisp<'e>(
    env: &'e Env,
    res: core_impl::ClassificationResult,
) -> emacs::Result<Value<'e>> {
    let cons = env.intern("cons")?;
    let list = env.intern("list")?;

    let p_nsfw = env.call(cons, (env.intern("nsfw")?, res.nsfw))?;
    let p_normal = env.call(cons, (env.intern("normal")?, res.normal))?;
    let p_width = env.call(cons, (env.intern("width")?, res.width as i64))?;
    let p_height = env.call(cons, (env.intern("height")?, res.height as i64))?;

    env.call(list, (p_nsfw, p_normal, p_width, p_height))
}

#[emacs::module(name = "image-nsfw-core", separator = "-")]
fn init(_env: &Env) -> emacs::Result<()> {
    Ok(())
}

#[defun]
fn version() -> emacs::Result<&'static str> {
    Ok(MODULE_VERSION)
}

#[defun]
fn load_model(model_path: String) -> emacs::Result<bool> {
    core_impl::load_model_from_path(&model_path)?;
    Ok(true)
}

#[defun]
fn model_loaded_p() -> emacs::Result<bool> {
    Ok(core_impl::is_model_loaded())
}

#[defun]
fn classify_file<'e>(env: &'e Env, file_path: String) -> emacs::Result<Value<'e>> {
    let res = core_impl::classify_file(&file_path)?;
    classification_to_lisp(env, res)
}

#[defun]
fn classify_bytes<'e>(env: &'e Env, data: Value<'e>) -> emacs::Result<Value<'e>> {
    let bytes = value_to_bytes(env, data)?;
    let res = core_impl::classify_bytes(&bytes)?;
    classification_to_lisp(env, res)
}

#[defun]
fn obscure_file<'e>(
    env: &'e Env,
    file_path: String,
    style: String,
    strength: f64,
) -> emacs::Result<Value<'e>> {
    let png = core_impl::obscure_file(&file_path, &style, strength as f32)?;
    bytes_to_unibyte_value(env, &png)
}

#[defun]
fn obscure_bytes<'e>(
    env: &'e Env,
    data: Value<'e>,
    style: String,
    strength: f64,
) -> emacs::Result<Value<'e>> {
    let bytes = value_to_bytes(env, data)?;
    let png = core_impl::obscure_bytes(&bytes, &style, strength as f32)?;
    bytes_to_unibyte_value(env, &png)
}

#[cfg(test)]
mod tests {
    use super::core_impl::*;
    use image::{DynamicImage, GenericImageView, ImageFormat, Rgb};
    use std::io::Cursor;

    fn sample_png_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut img = image::RgbImage::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x % 255) as u8, (y % 255) as u8, 128]);
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn test_softmax_two() {
        let (normal, nsfw) = softmax_two(&[2.0, -1.0]).unwrap();
        assert!(normal > 0.9);
        assert!(nsfw < 0.1);
        assert!((normal + nsfw - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_obscure_styles_produce_valid_png() {
        let raw = sample_png_bytes(64, 48);
        for style in ["blur", "pixelate", "solid"] {
            let out = obscure_bytes(&raw, style, 12.0).unwrap();
            let decoded = image::load_from_memory(&out).unwrap();
            assert_eq!(decoded.dimensions(), (64, 48));
        }
    }

    #[test]
    fn test_preprocess_shape_and_range() {
        let raw = sample_png_bytes(32, 32);
        let img = image::load_from_memory(&raw).unwrap();
        let tensor = preprocess_image(&img);
        assert_eq!(tensor.shape(), &[1, 3, 224, 224]);
        let vals = tensor.as_slice::<f32>().unwrap();
        assert!(vals.iter().all(|v| *v >= -1.001 && *v <= 1.001));
    }

    #[test]
    fn test_base64_roundtrip() {
        let raw = sample_png_bytes(16, 16);
        let encoded = base64_encode(&raw);
        let decoded = base64_decode(&encoded).unwrap();
        assert_eq!(raw, decoded);
    }

    #[test]
    fn test_real_model_when_env_set() {
        if let Ok(path) = std::env::var("IMAGE_NSFW_TEST_MODEL") {
            load_model_from_path(&path).unwrap();
            let raw = sample_png_bytes(64, 64);
            let res = classify_bytes(&raw).unwrap();
            println!("real model inference: {:?}", res);
            assert!((res.normal + res.nsfw - 1.0).abs() < 1e-3);
        }
    }
}
