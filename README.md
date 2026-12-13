# emacs-image-nsfw

Automatic, fully local NSFW image detection and blurring for GNU Emacs — with **zero Python**, **zero `image+`**, and **zero ImageMagick** dependencies.

`emacs-image-nsfw` intercepts Emacs image creation (`create-image`) and runs a quantized ViT ONNX classifier locally inside a native Rust dynamic module (`image-nsfw-core`). Images that exceed the configured NSFW threshold are automatically obscured (`blur`, `pixelate`, or `solid`) before rendering, and can be revealed or re-blurred at any time with a single command.

![emacs-image-nsfw demo](demo.gif)

## Features

- **Automatic Global Filtering**: Works across `org-mode`, `eww`, `shr`, `gnus`, `elfeed`, `image-mode`, and any Emacs package that displays images via `create-image` (both file-backed and in-memory byte images).
- **Zero External Runtime Dependencies**: No Python, no `image+`, no ImageMagick, no external `libonnxruntime` required. Inference and image obscuring run natively inside a single Rust dynamic module (`.dylib` / `.so` / `.dll`).
- **Quantized ONNX Model Auto-Download**: Uses the int8 quantized [`onnx-community/nsfw_image_detection-ONNX`](https://huggingface.co/onnx-community/nsfw_image_detection-ONNX) model (~87 MB), automatically downloaded from Hugging Face on first use.
- **Prebuilt Native Module Auto-Download**: Precompiled dynamic modules for macOS (Apple Silicon & Intel), Linux (`x86_64` & `aarch64`), and Windows (`x86_64`) are built via GitHub Actions and automatically downloaded from GitHub Releases.
- **Fast & Cached**: The ONNX model stays loaded in memory and classification results are cached by content hash or file metadata. Tiny UI icons (`< 48px`) and vector formats (`svg`, `xbm`, `xpm`) are skipped automatically.
- **Interactive Reveal / Re-Blur**: Toggle any obscured image at point with `M-x image-nsfw-toggle-image-at-point`.

## Requirements

- GNU Emacs 27.1 or later compiled with dynamic modules support (`(fboundp 'module-load)` returns `t`).
- Internet access on first run to auto-download the prebuilt dynamic module (from GitHub Releases) and quantized ONNX model (from Hugging Face).
  - Alternatively, build the module locally with `cargo` (`M-x image-nsfw-build-module` or `make build`).

## Installation

### Doom Emacs

In `packages.el`:

```elisp
(package! image-nsfw
  :recipe (:host github :repo "hwiorn/emacs-image-nsfw"))
```

In `config.el`:

```elisp
(use-package! image-nsfw
  :config
  (setq image-nsfw-threshold 0.60
        image-nsfw-style 'blur        ; 'blur, 'pixelate, or 'solid
        image-nsfw-strength 18.0)
  (image-nsfw-mode 1))
```

### `use-package` + `straight.el`

```elisp
(use-package image-nsfw
  :straight (:host github :repo "hwiorn/emacs-image-nsfw")
  :custom
  (image-nsfw-threshold 0.60)
  (image-nsfw-style 'blur)
  (image-nsfw-strength 18.0)
  :config
  (image-nsfw-mode 1))
```

### Manual / Local Build

```bash
git clone https://github.com/hwiorn/emacs-image-nsfw.git
cd emacs-image-nsfw
make build   # Compiles rust/ into image-nsfw-core.{dylib,so,dll}
make model   # Optional: pre-download quantized ONNX model from Hugging Face
```

Then add to your Emacs config:

```elisp
(add-to-list 'load-path "/path/to/emacs-image-nsfw")
(require 'image-nsfw)
(image-nsfw-mode 1)
```

## Usage & Commands

| Command | Description |
| --- | --- |
| `M-x image-nsfw-mode` | Toggle automatic NSFW image filtering globally |
| `M-x image-nsfw-toggle-image-at-point` | Toggle between obscured and original image at point |
| `M-x image-nsfw-reveal-image-at-point` | Reveal the original unobscured image at point |
| `M-x image-nsfw-blur-image-at-point` | Re-obscure the image at point |
| `M-x image-nsfw-check-image` | Inspect an image file and display its NSFW/Normal scores |
| `M-x image-nsfw-download-module` | Download (or re-download with `C-u`) the prebuilt dynamic module |
| `M-x image-nsfw-download-model` | Download (or re-download with `C-u`) the quantized ONNX model |
| `M-x image-nsfw-build-module` | Compile the native dynamic module locally with Cargo |
| `M-x image-nsfw-clear-cache` | Clear the in-memory classification cache |

## Configuration

```elisp
;; Sensitivity threshold (0.0 to 1.0)
(setq image-nsfw-threshold 0.60)

;; Obscuring style: 'blur, 'pixelate, or 'solid
(setq image-nsfw-style 'blur)

;; Blur sigma (for 'blur) or mosaic block size in pixels (for 'pixelate)
(setq image-nsfw-strength 18.0)

;; Skip small icons/favicons below this size (pixels)
(setq image-nsfw-min-size 48)

;; Skip specific major modes or file paths
(setq image-nsfw-excluded-modes '(dashboard-mode))
(setq image-nsfw-excluded-path-regexps '("/icons/" "/avatars/"))

;; Directory for downloaded module and ONNX model
(setq image-nsfw-data-dir (expand-file-name "image-nsfw" user-emacs-directory))

;; Enable diagnostic logs in *Messages*
(setq image-nsfw-debug t)
```

## Architecture

```text
Emacs (create-image advice in image-nsfw.el)
  │
  ├─► Skips vector formats (svg/xbm/xpm), excluded modes/paths
  ├─► Checks in-memory cache (SHA-256 or file mtime+size)
  └─► Calls native Rust module (image-nsfw-core.{dylib,so,dll})
        ├─► tract-onnx: runs quantized ViT ONNX model in-process
        └─► image crate: applies Gaussian blur / pixelate / solid fill -> PNG bytes
```

## Development & Testing

```bash
make test-rust    # Run Rust unit tests
make lint         # Byte-compile image-nsfw.el with warnings as errors
make test-elisp   # Build module and run Emacs ERT integration tests
make test         # Run all checks
```

To run the real quantized ONNX inference test inside ERT:

```bash
make model
IMAGE_NSFW_TEST_MODEL=~/.emacs.d/image-nsfw/model_quantized.onnx make test-elisp
```

## Author

Tim Lee `<hwiorn@gmail.com>`

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later).
