# emacs-image-nsfw

Automatic, fully local NSFW image detection and blurring for GNU Emacs — with **zero Python**, **zero `image+`**, and **zero ImageMagick** dependencies.

`emacs-image-nsfw` intercepts Emacs image creation (`create-image`) and runs a quantized ViT ONNX classifier locally inside a native Rust dynamic module (`image-nsfw-core`). Images that exceed the configured NSFW threshold are automatically obscured (`blur`, `pixelate`, or `solid`) before rendering, and can be revealed or re-blurred at any time with a single command.

![emacs-image-nsfw demo](demo.gif)

## Features

- **Automatic Global Filtering**: Works across `org-mode`, `eww`, `shr`, `gnus`, `elfeed`, `image-mode`, and any Emacs package that displays images via `create-image` (both file-backed and in-memory byte images).
- **Zero External Runtime Dependencies**: No Python, no `image+`, no ImageMagick, no external `libonnxruntime` required. Inference and image obscuring run natively inside a single Rust dynamic module (`.dylib` / `.so` / `.dll`).
- **Dual ONNX Model Support (`mobilenet` & `vit-int8`)**:
  - **`mobilenet` (Default, ~17.3 MB)**: Lightweight MobileNetV2 (`fyko/nsfw`), fast CPU inference (~tens of ms per image) ideal for interactive Emacs browsing.
  - **`vit-int8` (Optional, ~87.3 MB)**: Falconsai ViT-Base int8 quantized model from [`onnx-community/nsfw_image_detection-ONNX`](https://huggingface.co/onnx-community/nsfw_image_detection-ONNX) for higher classification accuracy.
  - Switch anytime via `(setq image-nsfw-model 'vit-int8)` or `M-x image-nsfw-select-model`. The native module automatically detects NHWC vs NCHW layout and applies static-shape ONNX graph optimization (constant folding, Conv+BN fusion, SIMD weight packing).
- **Prebuilt Native Module Auto-Download**: Precompiled dynamic modules for macOS (Apple Silicon & Intel), Linux (`x86_64` & `aarch64`), and Windows (`x86_64`) are built via GitHub Actions and automatically downloaded from GitHub Releases.
- **Fast, Single-Decode & Resolution-Capped Pipeline**:
  - **Single-Decode FFI (`inspect`)**: Decodes each image once in Rust, exits early before ONNX inference for tiny UI icons (`< 48px`), runs static-shape optimized ONNX inference on a fast two-stage resized `224×224` tensor, and generates the obscured PNG in the same call when flagged.
  - **Low-Res Obscuring (`<= 512px`)**: Large images (2K/4K+) are downscaled to at most `512px` (preserving aspect ratio) before blurring/pixelating and encoded directly without wasteful upscaling back to 4K — dramatically reducing PNG encoding time and Emacs memory usage.
  - **In-Memory Caching**: The ONNX model stays loaded in memory and classification results are cached by content hash or file metadata. Vector formats (`svg`, `xbm`, `xpm`) are skipped automatically.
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
| `M-x image-nsfw-mode` | Toggle automatic NSFW image filtering globally (ON / OFF) |
| `M-x image-nsfw-local-mode` | Enable/disable NSFW filtering only in the current buffer |
| `M-x image-nsfw-toggle-buffer` | Toggle NSFW filtering for the current buffer |
| `M-x image-nsfw-disable-in-buffer` | Disable NSFW filtering in the current buffer (overrides global mode) |
| `M-x image-nsfw-enable-in-buffer` | Re-enable NSFW filtering in the current buffer |
| `M-x image-nsfw-toggle-image-at-point` | Toggle between obscured and original image at point |
| `M-x image-nsfw-reveal-image-at-point` | Reveal the original unobscured image at point |
| `M-x image-nsfw-blur-image-at-point` | Re-obscure the image at point |
| `M-x image-nsfw-check-image` | Inspect an image file and display its NSFW/Normal scores |
| `M-x image-nsfw-download-module` | Download (or re-download with `C-u`) the prebuilt dynamic module |
| `M-x image-nsfw-download-model` | Download (or re-download with `C-u`) the configured ONNX model |
| `M-x image-nsfw-select-model` | Switch interactively between `mobilenet` (17.3 MB) and `vit-int8` (87.3 MB) |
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

### Selective Filtering & Disabling (Reddit, Communities, Specific Buffers)

You can either disable filtering where it is not needed, or restrict `image-nsfw` to run **only** in untrusted / community buffers (such as Reddit, RSS feeds, or web browsers).

#### Option 1: Enable Only in Specific Modes (`image-nsfw-local-mode`)

Do **not** enable global `image-nsfw-mode`; instead attach `image-nsfw-local-mode` to specific mode hooks:

```elisp
;; Run only in EWW, Elfeed, Gnus, and Reddit readers
(dolist (hook '(eww-mode-hook
                elfeed-show-mode-hook
                gnus-article-mode-hook
                reddigg-mode-hook))
  (add-hook hook #'image-nsfw-local-mode))
```

#### Option 2: Global Mode Restricted to Reddit & Community URLs / Buffers

Keep `image-nsfw-mode` enabled globally, and restrict it via `image-nsfw-included-url-regexps`, `image-nsfw-included-modes`, or `image-nsfw-included-buffer-regexps`:

```elisp
;; Only inspect images when viewing Reddit or community sites (EWW / Elfeed / Org files)
(setq image-nsfw-included-url-regexps
      '("reddit\\.com"
        "redd\\.it"
        "dcinside\\.com"
        "clien\\.net"
        "fmkorea\\.com"
        "ruliweb\\.com"
        "theqoo\\.net"))

;; Or restrict by major mode / buffer name:
;; (setq image-nsfw-included-modes '(eww-mode elfeed-show-mode reddigg-mode))
;; (setq image-nsfw-included-buffer-regexps '("\\*eww" "reddit" "\\*elfeed-entry\\*"))

(image-nsfw-mode 1)
```

#### Option 3: Disabling Globally, Per-Buffer, or Dynamically

```elisp
;; 1. Turn off globally
(image-nsfw-mode -1)

;; 2. Turn off only in the current buffer (interactive)
;; M-x image-nsfw-disable-in-buffer   (or M-x image-nsfw-toggle-buffer)

;; 3. Exclude trusted modes, buffer names, URLs, or local paths
(setq image-nsfw-excluded-modes '(dashboard-mode prog-mode dired-mode)
      image-nsfw-excluded-buffer-regexps '("\\*dashboard\\*")
      image-nsfw-excluded-url-regexps '("github\\.com" "docs\\.emacs")
      image-nsfw-excluded-path-regexps '("etc/images/" "/icons/" "/work/"))

;; 4. Temporarily suppress in Lisp code
(let ((image-nsfw-inhibit t))
  (insert-image (create-image "trusted-photo.png")))
```

## Architecture

```text
Emacs (create-image advice in image-nsfw.el)
  │
  ├─► Skips vector formats (svg/xbm/xpm), excluded modes/paths
  ├─► Checks in-memory cache (SHA-256 or file mtime+size)
  └─► Single-decode FFI call to Rust module (image-nsfw-core.{dylib,so,dll})
        ├─► Decodes image once; early-exits before ONNX if < min-size (48px)
        ├─► Fast 2-stage resize -> 224x224 -> tract-onnx optimized graph (SIMD)
        └─► If flagged: downscale <= 512px -> blur/pixelate/solid -> PNG bytes
```

## Performance (Apple Silicon, Release Build)

| Model | Size | Cold Load | `360×220` | `3840×2160` (4K, full decode + ONNX + 512px blur PNG) |
| --- | --- | --- | --- | --- |
| **`mobilenet` (Default)** | **17.3 MB** | **0.23s** | **~56ms** | **~227ms** (output ~2.8 KB) |
| `vit-int8` (Optional) | 87.3 MB | 2.23s | ~1.55s | ~1.7s |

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
