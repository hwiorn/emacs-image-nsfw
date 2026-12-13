//! Native Emacs dynamic module for local ONNX NSFW image detection and obscuring.
//!
//! Supports both:
//! - MobileNetV2 (`fyko/nsfw` model.onnx, 17.3 MB, NHWC [1,224,224,3], 5 classes)
//! - Falconsai ViT int8 (`onnx-community/nsfw_image_detection-ONNX`, 87.3 MB, NCHW [1,3,224,224], 2 classes)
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
    use tract_onnx::pb::tensor_shape_proto::dimension::Value as DimValue;
    use tract_onnx::prelude::*;

    const MODEL_IMAGE_SIZE: u32 = 224;
    const MAX_OBSCURE_DIM: u32 = 512;

    type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ModelLayout {
        /// NHWC [1, 224, 224, 3], pixel / 255.0 (e.g. MobileNetV2 / fyko/nsfw)
        NhwcUnit,
        /// NCHW [1, 3, 224, 224], pixel / 127.5 - 1.0 (e.g. Falconsai ViT int8)
        NchwCentered,
    }

    struct LoadedModel {
        path: String,
        layout: ModelLayout,
        plan: RunnableModel,
    }

    static MODEL_STATE: OnceLock<Mutex<Option<LoadedModel>>> = OnceLock::new();

    fn model_mutex() -> &'static Mutex<Option<LoadedModel>> {
        MODEL_STATE.get_or_init(|| Mutex::new(None))
    }

    /// Detect NHWC vs NCHW from the first ONNX graph input tensor shape.
    fn detect_layout(proto: &tract_onnx::pb::ModelProto) -> ModelLayout {
        let dims: Vec<Option<i64>> = proto
            .graph
            .as_ref()
            .and_then(|g| g.input.first())
            .and_then(|inp| inp.r#type.as_ref())
            .and_then(|ty| ty.value.as_ref())
            .and_then(|v| {
                let tract_onnx::pb::type_proto::Value::TensorType(tt) = v;
                tt.shape.as_ref()
            })
            .map(|shape| {
                shape
                    .dim
                    .iter()
                    .map(|d| match d.value {
                        Some(DimValue::DimValue(n)) => Some(n),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();

        if dims.len() == 4 && dims[3] == Some(3) {
            ModelLayout::NhwcUnit
        } else {
            ModelLayout::NchwCentered
        }
    }

    /// Load (or reload if path changed) an ONNX NSFW model with full tract graph optimization.
    pub fn load_model_from_path(model_path: &str) -> Result<ModelLayout> {
        let mut guard = model_mutex()
            .lock()
            .map_err(|_| anyhow!("Failed to acquire model lock"))?;

        if let Some(ref existing) = *guard {
            if existing.path == model_path {
                return Ok(existing.layout);
            }
        }

        if !Path::new(model_path).exists() {
            return Err(anyhow!("ONNX model file not found: {}", model_path));
        }

        let onnx = tract_onnx::onnx().with_ignore_output_shapes(true);
        let mut proto = onnx
            .proto_model_for_path(model_path)
            .map_err(|e| anyhow!("Failed to read ONNX protobuf at {}: {:#}", model_path, e))?;

        let layout = detect_layout(&proto);

        // Strip symbolic intermediate value_info hints (e.g. Hugging Face `floor(height/16)`).
        if let Some(ref mut graph) = proto.graph {
            graph.value_info.clear();
        }

        let input_shape = match layout {
            ModelLayout::NhwcUnit => {
                tvec!(1, MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize, 3)
            }
            ModelLayout::NchwCentered => {
                tvec!(1, 3, MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize)
            }
        };

        // Concrete static shape enables full declutter, Conv+BN fusion, constant folding,
        // and SIMD weight packing (ARM64 NEON / x86_64 AVX2/FMA) in tract.
        let model = onnx
            .model_for_proto_model(&proto)
            .map_err(|e| anyhow!("Failed to parse ONNX model at {}: {:#}", model_path, e))?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), input_shape))
            .map_err(|e| anyhow!("Failed to set ONNX input shape: {:#}", e))?
            .into_optimized()
            .map_err(|e| anyhow!("Failed to optimize ONNX model: {:#}", e))?
            .into_runnable()
            .map_err(|e| anyhow!("Failed to build runnable ONNX plan: {:#}", e))?;

        *guard = Some(LoadedModel {
            path: model_path.to_string(),
            layout,
            plan: model,
        });
        Ok(layout)
    }

    pub fn is_model_loaded() -> bool {
        model_mutex()
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn loaded_model_layout() -> Option<&'static str> {
        model_mutex().lock().ok().and_then(|guard| {
            guard.as_ref().map(|m| match m.layout {
                ModelLayout::NhwcUnit => "mobilenet-nhwc",
                ModelLayout::NchwCentered => "vit-nchw",
            })
        })
    }

    #[derive(Debug, Clone, Copy)]
    pub struct ClassificationResult {
        pub normal: f64,
        pub nsfw: f64,
        pub width: u32,
        pub height: u32,
    }

    /// Two-stage resize for very large images to avoid slow full-res filtering.
    fn fast_resize_224(img: &DynamicImage) -> image::RgbImage {
        let (w, h) = img.dimensions();
        if w > 672 || h > 672 {
            img.resize_exact(448, 448, FilterType::Nearest)
                .resize_exact(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, FilterType::Triangle)
                .to_rgb8()
        } else {
            img.resize_exact(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, FilterType::Triangle)
                .to_rgb8()
        }
    }

    pub fn preprocess_image(img: &DynamicImage, layout: ModelLayout) -> Tensor {
        let resized = fast_resize_224(img);
        let (w, h) = (MODEL_IMAGE_SIZE as usize, MODEL_IMAGE_SIZE as usize);

        match layout {
            ModelLayout::NhwcUnit => {
                // [1, 224, 224, 3], normalized to [0.0, 1.0]
                let raw = resized.as_raw();
                let mut data = Vec::with_capacity(raw.len());
                const INV_255: f32 = 1.0 / 255.0;
                for &b in raw {
                    data.push((b as f32) * INV_255);
                }
                Tensor::from_shape(&[1, h, w, 3], &data).expect("valid NHWC tensor shape")
            }
            ModelLayout::NchwCentered => {
                // [1, 3, 224, 224], normalized to [-1.0, 1.0]
                let mut data = vec![0f32; 3 * h * w];
                let plane_size = h * w;
                const INV_127_5: f32 = 1.0 / 127.5;
                for (y, row) in resized.rows().enumerate() {
                    let row_offset = y * w;
                    for (x, pixel) in row.enumerate() {
                        let idx = row_offset + x;
                        data[idx] = (pixel[0] as f32) * INV_127_5 - 1.0;
                        data[plane_size + idx] = (pixel[1] as f32) * INV_127_5 - 1.0;
                        data[2 * plane_size + idx] = (pixel[2] as f32) * INV_127_5 - 1.0;
                    }
                }
                Tensor::from_shape(&[1, 3, h, w], &data).expect("valid NCHW tensor shape")
            }
        }
    }

    pub fn softmax(logits: &[f32]) -> Result<Vec<f64>> {
        if logits.is_empty() {
            return Err(anyhow!("Empty ONNX output tensor"));
        }
        let max_val = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_val).exp()).collect();
        let sum: f64 = exps.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return Err(anyhow!("Invalid softmax denominator: {}", sum));
        }
        Ok(exps.into_iter().map(|e| e / sum).collect())
    }

    /// Interpret either 2-class [normal, nsfw] logits or 5-class [Drawings, Hentai, Neutral, Porn, Sexy] outputs.
    pub fn interpret_scores(raw: &[f32]) -> Result<(f64, f64)> {
        if raw.len() == 5 {
            // Check if already softmax probabilities in [0, 1] summing to ~1.0
            let sum: f64 = raw.iter().map(|&v| v as f64).sum();
            let already_probs = raw.iter().all(|&v| (0.0..=1.0001).contains(&v))
                && (sum - 1.0).abs() < 0.02;
            let probs: Vec<f64> = if already_probs {
                raw.iter().map(|&v| v as f64).collect()
            } else {
                softmax(raw)?
            };
            // [Drawings, Hentai, Neutral, Porn, Sexy]
            let normal = (probs[0] + probs[2]).clamp(0.0, 1.0);
            let nsfw = (probs[1] + probs[3] + probs[4]).clamp(0.0, 1.0);
            Ok((normal, nsfw))
        } else if raw.len() >= 2 {
            let probs = softmax(&raw[..2])?;
            Ok((probs[0], probs[1]))
        } else {
            Err(anyhow!(
                "Unexpected ONNX output size: expected 2 or 5 values, got {}",
                raw.len()
            ))
        }
    }

    pub fn classify_dynamic_image(img: &DynamicImage) -> Result<ClassificationResult> {
        let (width, height) = img.dimensions();

        let guard = model_mutex()
            .lock()
            .map_err(|_| anyhow!("Failed to acquire model lock"))?;
        let loaded = guard.as_ref().ok_or_else(|| {
            anyhow!("ONNX model is not loaded. Call image-nsfw-core-load-model first")
        })?;

        let input = preprocess_image(img, loaded.layout);
        let outputs = loaded
            .plan
            .run(tvec!(input.into()))
            .context("ONNX inference failed")?;

        let output = outputs[0]
            .to_array_view::<f32>()
            .context("Failed to read f32 scores from ONNX output")?;
        let values: Vec<f32> = output.iter().copied().collect();
        let (normal, nsfw) = interpret_scores(&values)?;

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

    #[derive(Debug, Clone)]
    pub struct InspectResult {
        pub normal: f64,
        pub nsfw: f64,
        pub width: u32,
        pub height: u32,
        pub skipped: bool,
        pub obscured_png: Option<Vec<u8>>,
    }

    pub fn inspect_dynamic_image(
        img: &DynamicImage,
        min_size: u32,
        threshold: f64,
        style: &str,
        strength: f32,
    ) -> Result<InspectResult> {
        let (width, height) = img.dimensions();
        if width < min_size && height < min_size {
            return Ok(InspectResult {
                normal: 1.0,
                nsfw: 0.0,
                width,
                height,
                skipped: true,
                obscured_png: None,
            });
        }

        let res = classify_dynamic_image(img)?;
        let obscured_png = if res.nsfw >= threshold {
            Some(obscure_dynamic_image(img, style, strength)?)
        } else {
            None
        };

        Ok(InspectResult {
            normal: res.normal,
            nsfw: res.nsfw,
            width: res.width,
            height: res.height,
            skipped: false,
            obscured_png,
        })
    }

    pub fn inspect_bytes(
        bytes: &[u8],
        min_size: u32,
        threshold: f64,
        style: &str,
        strength: f32,
    ) -> Result<InspectResult> {
        let img = image::load_from_memory(bytes).context("Failed to decode image bytes")?;
        inspect_dynamic_image(&img, min_size, threshold, style, strength)
    }

    pub fn inspect_file(
        path: &str,
        min_size: u32,
        threshold: f64,
        style: &str,
        strength: f32,
    ) -> Result<InspectResult> {
        let img = image::open(path).with_context(|| format!("Failed to open image: {}", path))?;
        inspect_dynamic_image(&img, min_size, threshold, style, strength)
    }

    /// Downscale large images to at most `MAX_OBSCURE_DIM` preserving aspect ratio.
    fn downscale_for_obscure(img: &DynamicImage) -> (DynamicImage, f32) {
        let (w, h) = img.dimensions();
        let max_dim = w.max(h);
        if max_dim <= MAX_OBSCURE_DIM {
            return (img.clone(), 1.0);
        }
        let scale = (MAX_OBSCURE_DIM as f32) / (max_dim as f32);
        let sw = ((w as f32) * scale).round().max(1.0) as u32;
        let sh = ((h as f32) * scale).round().max(1.0) as u32;
        let resized = if max_dim > MAX_OBSCURE_DIM * 2 {
            // Fast 2-stage downscale for 2K/4K+ images
            img.resize_exact(sw * 2, sh * 2, FilterType::Nearest)
                .resize_exact(sw, sh, FilterType::Triangle)
        } else {
            img.resize_exact(sw, sh, FilterType::Triangle)
        };
        (resized, scale)
    }

    /// Apply obscuring filter ("blur", "pixelate", or "solid") and encode as PNG bytes.
    /// Large images are kept at <= 512px max dimension to avoid costly 4K PNG encoding.
    pub fn obscure_dynamic_image(img: &DynamicImage, style: &str, strength: f32) -> Result<Vec<u8>> {
        let strength = strength.clamp(1.0, 200.0);
        let (working, scale) = downscale_for_obscure(img);
        let (w, h) = working.dimensions();

        let obscured: DynamicImage = match style {
            "pixelate" => {
                let block = ((strength * scale).round() as u32).max(2);
                let small_w = (w / block).max(1);
                let small_h = (h / block).max(1);
                let down = working.resize_exact(small_w, small_h, FilterType::Triangle);
                down.resize_exact(w, h, FilterType::Nearest)
            }
            "solid" => {
                let fill = Rgba([32, 32, 36, 255]);
                DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, fill))
            }
            _ => {
                let scaled_sigma = (strength * scale).max(2.0);
                working.blur(scaled_sigma)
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

fn inspect_to_lisp<'e>(
    env: &'e Env,
    res: core_impl::InspectResult,
) -> emacs::Result<Value<'e>> {
    let cons = env.intern("cons")?;
    let list = env.intern("list")?;

    let p_nsfw = env.call(cons, (env.intern("nsfw")?, res.nsfw))?;
    let p_normal = env.call(cons, (env.intern("normal")?, res.normal))?;
    let p_width = env.call(cons, (env.intern("width")?, res.width as i64))?;
    let p_height = env.call(cons, (env.intern("height")?, res.height as i64))?;
    let p_skipped = env.call(cons, (env.intern("skipped")?, res.skipped))?;
    let obscured_val = match res.obscured_png {
        Some(ref png) => bytes_to_unibyte_value(env, png)?,
        None => env.intern("nil")?,
    };
    let p_obscured = env.call(cons, (env.intern("obscured")?, obscured_val))?;

    env.call(list, (p_nsfw, p_normal, p_width, p_height, p_skipped, p_obscured))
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
fn model_layout() -> emacs::Result<Option<&'static str>> {
    Ok(core_impl::loaded_model_layout())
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

#[defun]
fn inspect_file<'e>(
    env: &'e Env,
    file_path: String,
    min_size: i64,
    threshold: f64,
    style: String,
    strength: f64,
) -> emacs::Result<Value<'e>> {
    let res = core_impl::inspect_file(
        &file_path,
        min_size.max(0) as u32,
        threshold,
        &style,
        strength as f32,
    )?;
    inspect_to_lisp(env, res)
}

#[defun]
fn inspect_bytes<'e>(
    env: &'e Env,
    data: Value<'e>,
    min_size: i64,
    threshold: f64,
    style: String,
    strength: f64,
) -> emacs::Result<Value<'e>> {
    let bytes = value_to_bytes(env, data)?;
    let res = core_impl::inspect_bytes(
        &bytes,
        min_size.max(0) as u32,
        threshold,
        &style,
        strength as f32,
    )?;
    inspect_to_lisp(env, res)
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
    fn test_interpret_two_class_logits() {
        let (normal, nsfw) = interpret_scores(&[2.0, -1.0]).unwrap();
        assert!(normal > 0.9);
        assert!(nsfw < 0.1);
        assert!((normal + nsfw - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_interpret_five_class_mobilenet_probs() {
        // [Drawings, Hentai, Neutral, Porn, Sexy]
        let (normal, nsfw) = interpret_scores(&[0.05, 0.10, 0.05, 0.70, 0.10]).unwrap();
        assert!((normal - 0.10).abs() < 1e-5);
        assert!((nsfw - 0.90).abs() < 1e-5);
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
    fn test_preprocess_both_layouts() {
        let raw = sample_png_bytes(32, 32);
        let img = image::load_from_memory(&raw).unwrap();

        let nhwc = preprocess_image(&img, ModelLayout::NhwcUnit);
        assert_eq!(nhwc.shape(), &[1, 224, 224, 3]);
        assert!(nhwc.as_slice::<f32>().unwrap().iter().all(|v| *v >= 0.0 && *v <= 1.001));

        let nchw = preprocess_image(&img, ModelLayout::NchwCentered);
        assert_eq!(nchw.shape(), &[1, 3, 224, 224]);
        assert!(nchw.as_slice::<f32>().unwrap().iter().all(|v| *v >= -1.001 && *v <= 1.001));
    }

    #[test]
    fn test_obscure_large_image_caps_at_512px() {
        let raw = sample_png_bytes(1600, 900);
        let out = obscure_bytes(&raw, "blur", 18.0).unwrap();
        let decoded = image::load_from_memory(&out).unwrap();
        let (w, h) = decoded.dimensions();
        assert_eq!(w, 512);
        assert_eq!(h, 288);
    }

    #[test]
    fn test_inspect_skips_tiny_image_without_model() {
        let raw = sample_png_bytes(16, 16);
        let res = inspect_bytes(&raw, 48, 0.6, "blur", 18.0).unwrap();
        assert!(res.skipped);
        assert!(res.obscured_png.is_none());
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
            let layout = load_model_from_path(&path).unwrap();
            let raw = sample_png_bytes(64, 64);
            let res = classify_bytes(&raw).unwrap();
            println!("real model ({:?}) inference: {:?}", layout, res);
            assert!((res.normal + res.nsfw - 1.0).abs() < 0.02);
        }
    }
}
