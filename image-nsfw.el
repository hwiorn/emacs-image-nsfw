;;; image-nsfw.el --- Automatic local NSFW image detection and blurring for Emacs -*- lexical-binding: t; -*-

;; Author: Tim Lee <hwiorn@gmail.com>
;; Maintainer: Tim Lee <hwiorn@gmail.com>
;; URL: https://github.com/hwiorn/emacs-image-nsfw
;; Version: 0.2.2
;; Package-Requires: ((emacs "27.1"))
;; Keywords: multimedia, images, nsfw, privacy

;; This program is free software; you can redistribute it and/or
;; modify it under the terms of the GNU General Public License as
;; published by the Free Software Foundation; either version 3, or (at
;; your option) any later version.

;; This program is distributed in the hope that it will be useful, but
;; WITHOUT ANY WARRANTY; without even the implied warranty of
;; MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
;; General Public License for more details.

;; You should have received a copy of the GNU General Public License
;; along with GNU Emacs; see the file COPYING.  If not, write to the
;; Free Software Foundation, Inc., 51 Franklin Street, Fifth Floor,
;; Boston, MA 02110-1301, USA.

;;; Commentary:

;; `image-nsfw' automatically inspects images displayed in Emacs using a
;; local quantized ONNX model via a native Rust dynamic module
;; (`image-nsfw-core'), with zero Python or `image+' dependencies.
;;
;; When an image exceeds `image-nsfw-threshold', it is automatically
;; obscured (blur, pixelate, or solid fill) before display.  Users can
;; reveal or re-blur any image at point with
;; `image-nsfw-toggle-image-at-point'.
;;
;; Quick start:
;;   (require 'image-nsfw)
;;   (image-nsfw-mode 1)

;;; Code:

(require 'cl-lib)
(require 'image)
(require 'url)

(declare-function image-nsfw-core-version "image-nsfw-core")
(declare-function image-nsfw-core-load-model "image-nsfw-core" (model-path))
(declare-function image-nsfw-core-model-loaded-p "image-nsfw-core")
(declare-function image-nsfw-core-model-layout "image-nsfw-core")
(declare-function image-nsfw-core-classify-file "image-nsfw-core" (file-path))
(declare-function image-nsfw-core-classify-bytes "image-nsfw-core" (data))
(declare-function image-nsfw-core-obscure-file "image-nsfw-core" (file-path style strength))
(declare-function image-nsfw-core-obscure-bytes "image-nsfw-core" (data style strength))
(declare-function image-nsfw-core-inspect-file "image-nsfw-core"
                  (file-path min-size threshold style strength))
(declare-function image-nsfw-core-inspect-bytes "image-nsfw-core"
                  (data min-size threshold style strength))

(defgroup image-nsfw nil
  "Automatic local NSFW image detection and obscuring for Emacs."
  :group 'multimedia
  :prefix "image-nsfw-")

(defcustom image-nsfw-threshold 0.60
  "NSFW probability threshold (0.0 to 1.0) above which images are obscured."
  :type 'float
  :group 'image-nsfw)

(defcustom image-nsfw-style 'blur
  "Obscuring style applied to images classified as NSFW."
  :type '(choice (const :tag "Gaussian Blur" blur)
                 (const :tag "Pixelate (Mosaic)" pixelate)
                 (const :tag "Solid Fill" solid))
  :group 'image-nsfw)

(defcustom image-nsfw-strength 18.0
  "Strength parameter for obscuring.
For `blur', this is the Gaussian sigma.
For `pixelate', this is the mosaic block size in pixels."
  :type 'number
  :group 'image-nsfw)

(defcustom image-nsfw-min-size 48
  "Minimum width or height (in pixels) required to evaluate an image.
Images smaller than this in both dimensions (such as UI icons) are skipped."
  :type 'integer
  :group 'image-nsfw)

(defcustom image-nsfw-data-dir
  (expand-file-name "image-nsfw" user-emacs-directory)
  "Directory used to store downloaded native modules and ONNX models."
  :type 'directory
  :group 'image-nsfw)

(defcustom image-nsfw-release-base-url
  "https://github.com/hwiorn/emacs-image-nsfw/releases"
  "Base GitHub Releases URL for downloading prebuilt dynamic modules."
  :type 'string
  :group 'image-nsfw)

(defcustom image-nsfw-release-version "latest"
  "Release tag to download prebuilt dynamic modules from.
Use \"latest\" for the newest release, or a specific tag such as \"v0.1.0\"."
  :type 'string
  :group 'image-nsfw)

(defconst image-nsfw-model-presets
  '((mobilenet
     :filename "mobilenet_nsfw.onnx"
     :url "https://github.com/fyko/nsfw/releases/download/v0.3.0/model.onnx"
     :description "MobileNetV2 (17.3 MB, fast, 5-class)")
    (vit-int8
     :filename "model_quantized.onnx"
     :url "https://huggingface.co/onnx-community/nsfw_image_detection-ONNX/resolve/main/onnx/model_quantized.onnx"
     :description "Falconsai ViT-Base int8 quantized (87.3 MB, high accuracy, 2-class)"))
  "Built-in ONNX model presets supported by `image-nsfw'.")

(defcustom image-nsfw-model 'mobilenet
  "Built-in ONNX NSFW model preset to use.
`mobilenet' (default, 17.3 MB) is lightweight and fast for Emacs use.
`vit-int8' (87.3 MB, Hugging Face) offers higher ViT accuracy at higher cost."
  :type '(choice (const :tag "MobileNetV2 (17.3 MB, fast)" mobilenet)
                 (const :tag "Falconsai ViT int8 (87.3 MB, Hugging Face)" vit-int8))
  :group 'image-nsfw)

(defcustom image-nsfw-model-url nil
  "Explicit download URL for the ONNX model.
When nil, resolved automatically from `image-nsfw-model' preset."
  :type '(choice (const :tag "Preset default" nil)
                 (string :tag "Custom ONNX model URL"))
  :group 'image-nsfw)

(defcustom image-nsfw-model-file nil
  "Explicit path to the ONNX model file.
When nil, resolved inside `image-nsfw-data-dir' according to `image-nsfw-model'."
  :type '(choice (const :tag "Preset default in image-nsfw-data-dir" nil)
                 (file :tag "Custom ONNX model path"))
  :group 'image-nsfw)

(defcustom image-nsfw-module-file nil
  "Explicit path to the compiled `image-nsfw-core' dynamic module.
When nil, searches the package directory, local Rust build output, and
`image-nsfw-data-dir'."
  :type '(choice (const :tag "Auto-detect" nil)
                 (file :tag "Custom dynamic module path"))
  :group 'image-nsfw)

(defcustom image-nsfw-auto-download t
  "When non-nil, automatically download the dynamic module and ONNX model."
  :type 'boolean
  :group 'image-nsfw)

(defcustom image-nsfw-included-modes nil
  "When non-nil, global `image-nsfw-mode' only runs in these major modes.
Matched via `derived-mode-p' (e.g. `(eww-mode elfeed-show-mode reddigg-mode)')."
  :type '(repeat symbol)
  :group 'image-nsfw)

(defcustom image-nsfw-excluded-modes nil
  "List of major modes where automatic NSFW filtering is disabled.
Matched via `derived-mode-p'."
  :type '(repeat symbol)
  :group 'image-nsfw)

(defcustom image-nsfw-included-buffer-regexps nil
  "When non-nil, global `image-nsfw-mode' only runs in matching buffer names.
Example: `(\"\\\\*eww\" \"reddit\" \"\\\\*elfeed-entry\\\\*\")'."
  :type '(repeat regexp)
  :group 'image-nsfw)

(defcustom image-nsfw-excluded-buffer-regexps nil
  "List of regular expressions matching buffer names exempt from filtering."
  :type '(repeat regexp)
  :group 'image-nsfw)

(defcustom image-nsfw-included-url-regexps nil
  "When non-nil, global `image-nsfw-mode' only runs on matching page URLs.
Inspects `eww-current-url', `elfeed-show-entry', or `buffer-file-name'.
Example: `(\"reddit\\\\.com\" \"redd\\\\.it\" \"dcinside\\\\.com\" \"clien\\\\.net\")'."
  :type '(repeat regexp)
  :group 'image-nsfw)

(defcustom image-nsfw-excluded-url-regexps nil
  "List of regular expressions matching page URLs exempt from NSFW filtering."
  :type '(repeat regexp)
  :group 'image-nsfw)

(defcustom image-nsfw-excluded-path-regexps nil
  "List of regular expressions matching file paths exempt from NSFW filtering."
  :type '(repeat regexp)
  :group 'image-nsfw)

(defcustom image-nsfw-cache-max-entries 512
  "Maximum number of classification results kept in the in-memory cache."
  :type 'integer
  :group 'image-nsfw)

(defcustom image-nsfw-debug nil
  "When non-nil, emit diagnostic messages to `*Messages*'."
  :type 'boolean
  :group 'image-nsfw)

(defconst image-nsfw--source-dir
  (file-name-directory (or load-file-name buffer-file-name default-directory))
  "Directory containing `image-nsfw.el'.")

(defconst image-nsfw--skip-types
  '(svg xbm xpm postscript pbm)
  "Image types skipped because they are vector/monochrome UI graphics.")

(defvar image-nsfw-mode nil
  "Non-nil when global `image-nsfw-mode' is enabled.")

(defvar-local image-nsfw-local-mode nil
  "Non-nil when buffer-local `image-nsfw-local-mode' is enabled.")

(defvar-local image-nsfw-inhibit nil
  "When non-nil, disable automatic NSFW filtering in the current buffer.
Can also be let-bound dynamically to temporarily suppress filtering.")

(defvar image-nsfw--in-progress nil
  "Dynamic recursion guard to prevent `create-image' advice re-entry.")

(defvar image-nsfw--cache (make-hash-table :test 'equal)
  "Cache mapping image keys to classification alists.")

(defvar image-nsfw--module-loaded nil
  "Non-nil once `image-nsfw-core' dynamic module has been loaded.")

(defvar image-nsfw--loaded-model-path nil
  "Path of the ONNX model currently loaded in `image-nsfw-core'.")

(defun image-nsfw--log (fmt &rest args)
  "Log formatted message FMT with ARGS when `image-nsfw-debug' is non-nil."
  (when image-nsfw-debug
    (apply #'message (concat "[image-nsfw] " fmt) args)))

(defun image-nsfw--platform-target ()
  "Return a cons cell (TARGET-TRIPLE . MODULE-EXT) for the current platform."
  (let* ((arch (cond
                ((string-match-p "aarch64\\|arm64" system-configuration) "aarch64")
                ((string-match-p "x86_64\\|amd64" system-configuration) "x86_64")
                (t (error "Unsupported CPU architecture: %s" system-configuration))))
         (ext (or module-file-suffix
                  (pcase system-type
                    ('darwin ".dylib")
                    ('windows-nt ".dll")
                    (_ ".so"))))
         (target (pcase system-type
                   ('darwin (format "%s-apple-darwin" arch))
                   ('gnu/linux (format "%s-unknown-linux-gnu" arch))
                   ('windows-nt (format "%s-pc-windows-msvc" arch))
                   (_ (error "Unsupported operating system: %s" system-type)))))
    (cons target ext)))

(defun image-nsfw--release-asset-url ()
  "Return the GitHub Release asset download URL for the current platform."
  (pcase-let ((`(,target . ,ext) (image-nsfw--platform-target)))
    (let ((asset (format "image-nsfw-core-%s%s" target ext)))
      (if (string= image-nsfw-release-version "latest")
          (format "%s/latest/download/%s" image-nsfw-release-base-url asset)
        (format "%s/download/%s/%s"
                image-nsfw-release-base-url
                image-nsfw-release-version
                asset)))))

(defun image-nsfw--model-preset ()
  "Return the plist for the currently selected `image-nsfw-model'."
  (or (alist-get image-nsfw-model image-nsfw-model-presets)
      (error "Unknown `image-nsfw-model' preset: %S" image-nsfw-model)))

(defun image-nsfw--resolved-model-url ()
  "Return the resolved download URL for the active ONNX model."
  (or image-nsfw-model-url
      (plist-get (image-nsfw--model-preset) :url)))

(defun image-nsfw--resolved-model-path ()
  "Return the resolved local path for the active ONNX model."
  (or image-nsfw-model-file
      (expand-file-name (plist-get (image-nsfw--model-preset) :filename)
                        image-nsfw-data-dir)))

(defun image-nsfw--default-module-path ()
  "Return the default path for storing a downloaded dynamic module."
  (let ((ext (cdr (image-nsfw--platform-target))))
    (expand-file-name (concat "image-nsfw-core" ext) image-nsfw-data-dir)))

(defun image-nsfw--find-module-path ()
  "Locate an existing `image-nsfw-core' dynamic module, or return nil."
  (let* ((ext (cdr (image-nsfw--platform-target)))
         (candidates
          (delq nil
                (list
                 image-nsfw-module-file
                 (expand-file-name (concat "image-nsfw-core" ext) image-nsfw--source-dir)
                 (expand-file-name (concat "rust/target/release/libimage_nsfw_core" ext)
                                   image-nsfw--source-dir)
                 (expand-file-name (concat "rust/target/release/image_nsfw_core" ext)
                                   image-nsfw--source-dir)
                 (image-nsfw--default-module-path)))))
    (cl-find-if #'file-readable-p candidates)))

(defun image-nsfw--download-file (url dest label)
  "Download URL to DEST atomically, displaying progress for LABEL."
  (make-directory (file-name-directory dest) t)
  (let ((tmp (concat dest ".tmp")))
    (when (file-exists-p tmp)
      (delete-file tmp))
    (message "[image-nsfw] Downloading %s from %s..." label url)
    (unwind-protect
        (progn
          (if (executable-find "curl")
              (let ((exit-code (call-process "curl" nil nil nil
                                             "-fsSL" "--retry" "3"
                                             "-o" tmp url)))
                (unless (zerop exit-code)
                  (error "curl failed with exit code %d while downloading %s"
                         exit-code url)))
            (url-copy-file url tmp t))
          (unless (and (file-exists-p tmp) (> (file-attribute-size (file-attributes tmp)) 0))
            (error "Downloaded file is empty: %s" url))
          (rename-file tmp dest t)
          (message "[image-nsfw] Downloaded %s -> %s" label dest)
          dest)
      (when (file-exists-p tmp)
        (ignore-errors (delete-file tmp))))))

;;;###autoload
(defun image-nsfw-download-module (&optional force)
  "Download the prebuilt `image-nsfw-core' dynamic module from GitHub Releases.
With prefix argument FORCE, overwrite any existing module."
  (interactive "P")
  (let ((dest (image-nsfw--default-module-path)))
    (if (and (not force) (file-readable-p dest))
        (progn
          (message "[image-nsfw] Module already exists at %s" dest)
          dest)
      (image-nsfw--download-file (image-nsfw--release-asset-url) dest "native module"))))

;;;###autoload
(defun image-nsfw-download-model (&optional force)
  "Download the configured NSFW ONNX model (`image-nsfw-model').
With prefix argument FORCE, overwrite any existing model file."
  (interactive "P")
  (let ((dest (image-nsfw--resolved-model-path))
        (url (image-nsfw--resolved-model-url)))
    (if (and (not force) (file-readable-p dest))
        (progn
          (message "[image-nsfw] Model already exists at %s" dest)
          dest)
      (image-nsfw--download-file url dest (format "%s ONNX model" image-nsfw-model)))))

;;;###autoload
(defun image-nsfw-select-model (model)
  "Interactively switch `image-nsfw-model' to MODEL (`mobilenet' or `vit-int8')."
  (interactive
   (list (intern (completing-read
                  "Select NSFW ONNX model: "
                  (mapcar (lambda (entry) (symbol-name (car entry)))
                          image-nsfw-model-presets)
                  nil t))))
  (setq image-nsfw-model model
        image-nsfw-model-file nil
        image-nsfw-model-url nil)
  (clrhash image-nsfw--cache)
  (let ((model-path (image-nsfw--resolved-model-path)))
    (when (or (file-readable-p model-path) image-nsfw-auto-download)
      (unless (file-readable-p model-path)
        (image-nsfw-download-model))
      (when (or image-nsfw--module-loaded (featurep 'image-nsfw-core))
        (image-nsfw-core-load-model model-path))))
  (message "[image-nsfw] Active model switched to %s (%s)"
           model (plist-get (image-nsfw--model-preset) :description)))

;;;###autoload
(defun image-nsfw-build-module ()
  "Build the `image-nsfw-core' dynamic module locally using Cargo."
  (interactive)
  (unless (executable-find "cargo")
    (user-error "Cargo not found in PATH; install Rust or use `image-nsfw-download-module'"))
  (let* ((rust-dir (expand-file-name "rust" image-nsfw--source-dir))
         (default-directory rust-dir))
    (unless (file-directory-p rust-dir)
      (user-error "Rust source directory not found: %s" rust-dir))
    (message "[image-nsfw] Building native module in %s..." rust-dir)
    (let ((exit-code (call-process "cargo" nil "*image-nsfw-build*" t "build" "--release")))
      (unless (zerop exit-code)
        (pop-to-buffer "*image-nsfw-build*")
        (error "Cargo build failed with exit code %d" exit-code)))
    (let* ((ext (cdr (image-nsfw--platform-target)))
           (built (or (cl-find-if
                       #'file-readable-p
                       (list (expand-file-name (concat "target/release/libimage_nsfw_core" ext) rust-dir)
                             (expand-file-name (concat "target/release/image_nsfw_core" ext) rust-dir)))
                      (error "Built module artifact not found in %s/target/release" rust-dir)))
           (dest (image-nsfw--default-module-path)))
      (make-directory (file-name-directory dest) t)
      (copy-file built dest t)
      (message "[image-nsfw] Built and installed native module -> %s" dest)
      dest)))

(defun image-nsfw-ensure-ready ()
  "Ensure the native dynamic module and quantized ONNX model are loaded."
  (unless (fboundp 'module-load)
    (error "This Emacs binary was not built with dynamic module support"))
  (unless (or image-nsfw--module-loaded (featurep 'image-nsfw-core))
    (let ((mod-path (image-nsfw--find-module-path)))
      (unless mod-path
        (if image-nsfw-auto-download
            (setq mod-path (image-nsfw-download-module))
          (error "Native module not found; run `image-nsfw-download-module' or `image-nsfw-build-module'")))
      (module-load mod-path)
      (setq image-nsfw--module-loaded t)))
  (let ((model-path (image-nsfw--resolved-model-path)))
    (unless (and (image-nsfw-core-model-loaded-p)
                 (equal image-nsfw--loaded-model-path model-path))
      (unless (file-readable-p model-path)
        (if image-nsfw-auto-download
            (image-nsfw-download-model)
          (error "ONNX model not found at %s; run `image-nsfw-download-model'" model-path)))
      (image-nsfw-core-load-model model-path)
      (setq image-nsfw--loaded-model-path model-path)))
  t)

(defun image-nsfw--cache-key (file-or-data data-p)
  "Compute a stable cache key for FILE-OR-DATA given DATA-P."
  (if data-p
      (cons 'data (secure-hash 'sha256 file-or-data))
    (when-let* ((attrs (file-attributes file-or-data)))
      (list 'file
            (expand-file-name file-or-data)
            (file-attribute-size attrs)
            (file-attribute-modification-time attrs)))))

(defun image-nsfw--cache-put (key value)
  "Store KEY -> VALUE in `image-nsfw--cache', bounding cache size."
  (when (>= (hash-table-count image-nsfw--cache) image-nsfw-cache-max-entries)
    (clrhash image-nsfw--cache))
  (puthash key value image-nsfw--cache))

(defun image-nsfw--classify (file-or-data data-p)
  "Classify FILE-OR-DATA (raw bytes if DATA-P is non-nil), using cache."
  (image-nsfw-ensure-ready)
  (let* ((key (image-nsfw--cache-key file-or-data data-p))
         (cached (and key (gethash key image-nsfw--cache))))
    (or cached
        (let ((result (if data-p
                          (image-nsfw-core-classify-bytes file-or-data)
                        (image-nsfw-core-classify-file (expand-file-name file-or-data)))))
          (when key
            (image-nsfw--cache-put key result))
          result))))

(defun image-nsfw--obscure (file-or-data data-p)
  "Return obscured PNG bytes for FILE-OR-DATA according to user style."
  (image-nsfw-ensure-ready)
  (let ((style (symbol-name image-nsfw-style))
        (strength (float image-nsfw-strength)))
    (if data-p
        (image-nsfw-core-obscure-bytes file-or-data style strength)
      (image-nsfw-core-obscure-file (expand-file-name file-or-data) style strength))))

(defun image-nsfw--current-buffer-url ()
  "Return the URL associated with the current buffer, if any."
  (cond
   ((and (boundp 'eww-data) (listp eww-data) (plist-get eww-data :url))
    (plist-get eww-data :url))
   ((and (boundp 'eww-current-url) (stringp eww-current-url))
    eww-current-url)
   ((and (boundp 'elfeed-show-entry) elfeed-show-entry
         (fboundp 'elfeed-entry-link))
    (elfeed-entry-link elfeed-show-entry))
   ((stringp buffer-file-name)
    buffer-file-name)
   (t nil)))

(defun image-nsfw--matches-any-regexp-p (str regexps)
  "Return non-nil if string STR matches any regexp in REGEXPS."
  (and (stringp str)
       (cl-some (lambda (re) (string-match-p re str)) regexps)))

(defun image-nsfw--active-in-buffer-p ()
  "Return non-nil if automatic NSFW filtering should run in the current buffer."
  (cond
   (image-nsfw-inhibit nil)
   (image-nsfw-local-mode t)
   ((not image-nsfw-mode) nil)
   ((and image-nsfw-excluded-modes
         (apply #'derived-mode-p image-nsfw-excluded-modes))
    nil)
   ((and image-nsfw-excluded-buffer-regexps
         (image-nsfw--matches-any-regexp-p (buffer-name)
                                            image-nsfw-excluded-buffer-regexps))
    nil)
   ((and image-nsfw-excluded-url-regexps
         (image-nsfw--matches-any-regexp-p (image-nsfw--current-buffer-url)
                                            image-nsfw-excluded-url-regexps))
    nil)
   ((and image-nsfw-included-modes
         (not (apply #'derived-mode-p image-nsfw-included-modes)))
    nil)
   ((and image-nsfw-included-buffer-regexps
         (not (image-nsfw--matches-any-regexp-p (buffer-name)
                                                image-nsfw-included-buffer-regexps)))
    nil)
   ((and image-nsfw-included-url-regexps
         (not (image-nsfw--matches-any-regexp-p (image-nsfw--current-buffer-url)
                                                image-nsfw-included-url-regexps)))
    nil)
   (t t)))

(defun image-nsfw--excluded-p (file-or-data type data-p)
  "Return non-nil if FILE-OR-DATA with TYPE and DATA-P should skip filtering."
  (or (not (image-nsfw--active-in-buffer-p))
      (memq type image-nsfw--skip-types)
      (and (not data-p)
           (stringp file-or-data)
           (or (not (file-readable-p file-or-data))
               (string-match-p "\\.\\(svg\\|xbm\\|xpm\\|eps\\|ps\\)\\'" file-or-data)
               (image-nsfw--matches-any-regexp-p file-or-data
                                                 image-nsfw-excluded-path-regexps)))))

(defun image-nsfw--should-obscure-p (classification)
  "Return non-nil when CLASSIFICATION exceeds threshold and min-size."
  (let ((nsfw (alist-get 'nsfw classification 0.0))
        (w (alist-get 'width classification 0))
        (h (alist-get 'height classification 0)))
    (and (or (>= w image-nsfw-min-size)
             (>= h image-nsfw-min-size))
         (>= nsfw image-nsfw-threshold))))

(defun image-nsfw--inspect (file-or-data data-p)
  "Single-decode inspect of FILE-OR-DATA: min-size check, ONNX, and obscure.
Returns an alist with `nsfw', `normal', `width', `height', and optional
`obscured' PNG bytes when the image exceeds `image-nsfw-threshold'."
  (image-nsfw-ensure-ready)
  (let* ((key (image-nsfw--cache-key file-or-data data-p))
         (cached (and key (gethash key image-nsfw--cache))))
    (if cached
        (if (image-nsfw--should-obscure-p cached)
            (cons (cons 'obscured (image-nsfw--obscure file-or-data data-p)) cached)
          cached)
      (if (fboundp (if data-p
                       'image-nsfw-core-inspect-bytes
                     'image-nsfw-core-inspect-file))
          (let* ((style (symbol-name image-nsfw-style))
                 (strength (float image-nsfw-strength))
                 (res (if data-p
                          (image-nsfw-core-inspect-bytes
                           file-or-data image-nsfw-min-size (float image-nsfw-threshold)
                           style strength)
                        (image-nsfw-core-inspect-file
                         (expand-file-name file-or-data) image-nsfw-min-size
                         (float image-nsfw-threshold) style strength)))
                 (summary (list (cons 'nsfw (alist-get 'nsfw res 0.0))
                                (cons 'normal (alist-get 'normal res 1.0))
                                (cons 'width (alist-get 'width res 0))
                                (cons 'height (alist-get 'height res 0)))))
            (when key
              (image-nsfw--cache-put key summary))
            res)
        (let ((res (image-nsfw--classify file-or-data data-p)))
          (if (image-nsfw--should-obscure-p res)
              (cons (cons 'obscured (image-nsfw--obscure file-or-data data-p)) res)
            res))))))

(defun image-nsfw--create-image-advice (orig-fn file-or-data &optional type data-p &rest props)
  "Around-advice for `create-image' that obscures NSFW images automatically."
  (if (or image-nsfw--in-progress
          (not (stringp file-or-data))
          (image-nsfw--excluded-p file-or-data type data-p))
      (apply orig-fn file-or-data type data-p props)
    (let ((image-nsfw--in-progress t))
      (condition-case err
          (let* ((result (image-nsfw--inspect file-or-data data-p))
                 (obscured-bytes (alist-get 'obscured result)))
            (image-nsfw--log "score=%.4f (w=%d h=%d skipped=%s) target=%s"
                             (alist-get 'nsfw result 0.0)
                             (alist-get 'width result 0)
                             (alist-get 'height result 0)
                             (if (alist-get 'skipped result) "t" "nil")
                             (if data-p "<bytes>" file-or-data))
            (if obscured-bytes
                (let ((img (apply orig-fn obscured-bytes 'png t props)))
                  (when (consp img)
                    (plist-put (cdr img) :image-nsfw-obscured t)
                    (plist-put (cdr img) :image-nsfw-score (alist-get 'nsfw result 0.0))
                    (plist-put (cdr img) :image-nsfw-original
                               (list file-or-data type data-p props)))
                  img)
              (apply orig-fn file-or-data type data-p props)))
        (error
         (image-nsfw--log "Skipping image due to error: %s" (error-message-string err))
         (apply orig-fn file-or-data type data-p props))))))

(defun image-nsfw--find-image-at-point ()
  "Return a plist describing the image display at point, or nil."
  (let* ((ov (cl-find-if
              (lambda (o)
                (let ((disp (overlay-get o 'display)))
                  (and (consp disp) (eq (car disp) 'image))))
              (overlays-at (point))))
         (disp (if ov
                   (overlay-get ov 'display)
                 (get-text-property (point) 'display))))
    (when (and (consp disp) (eq (car disp) 'image))
      (if ov
          (list :kind 'overlay :overlay ov :image disp)
        (let ((start (or (previous-single-property-change (1+ (point)) 'display)
                         (point-min)))
              (end (or (next-single-property-change (point) 'display)
                       (point-max))))
          (list :kind 'text :start start :end end :image disp))))))

(defun image-nsfw--replace-display (loc new-image)
  "Replace image display at LOC with NEW-IMAGE."
  (pcase (plist-get loc :kind)
    ('overlay
     (overlay-put (plist-get loc :overlay) 'display new-image))
    ('text
     (let ((inhibit-read-only t))
       (put-text-property (plist-get loc :start)
                          (plist-get loc :end)
                          'display
                          new-image)))))

;;;###autoload
(defun image-nsfw-reveal-image-at-point ()
  "Reveal the original unobscured image at point."
  (interactive)
  (let* ((loc (image-nsfw--find-image-at-point))
         (img (plist-get loc :image)))
    (unless img
      (user-error "No image found at point"))
    (let ((orig (plist-get (cdr img) :image-nsfw-original)))
      (unless orig
        (user-error "Image at point is not obscured by image-nsfw"))
      (let* ((image-nsfw--in-progress t)
             (revealed (apply #'create-image
                              (nth 0 orig) (nth 1 orig) (nth 2 orig) (nth 3 orig))))
        (when (consp revealed)
          (plist-put (cdr revealed) :image-nsfw-obscured nil)
          (plist-put (cdr revealed) :image-nsfw-score
                     (plist-get (cdr img) :image-nsfw-score))
          (plist-put (cdr revealed) :image-nsfw-original orig))
        (image-nsfw--replace-display loc revealed)
        (message "[image-nsfw] Revealed original image")))))

;;;###autoload
(defun image-nsfw-blur-image-at-point ()
  "Re-obscure the image at point."
  (interactive)
  (let* ((loc (image-nsfw--find-image-at-point))
         (img (plist-get loc :image)))
    (unless img
      (user-error "No image found at point"))
    (let* ((orig (or (plist-get (cdr img) :image-nsfw-original)
                     (let ((file (plist-get (cdr img) :file))
                           (data (plist-get (cdr img) :data))
                           (type (plist-get (cdr img) :type)))
                       (cond
                        (data (list data type t nil))
                        (file (list file type nil nil))))))
           (file-or-data (nth 0 orig))
           (data-p (nth 2 orig))
           (props (nth 3 orig)))
      (unless file-or-data
        (user-error "Cannot locate image source at point"))
      (let* ((image-nsfw--in-progress t)
             (obscured-bytes (image-nsfw--obscure file-or-data data-p))
             (obscured (apply #'create-image obscured-bytes 'png t props)))
        (when (consp obscured)
          (plist-put (cdr obscured) :image-nsfw-obscured t)
          (plist-put (cdr obscured) :image-nsfw-score
                     (plist-get (cdr img) :image-nsfw-score))
          (plist-put (cdr obscured) :image-nsfw-original orig))
        (image-nsfw--replace-display loc obscured)
        (message "[image-nsfw] Obscured image (%s)" image-nsfw-style)))))

;;;###autoload
(defun image-nsfw-toggle-image-at-point ()
  "Toggle between obscured and revealed display for the image at point."
  (interactive)
  (let* ((loc (image-nsfw--find-image-at-point))
         (img (plist-get loc :image)))
    (unless img
      (user-error "No image found at point"))
    (if (plist-get (cdr img) :image-nsfw-obscured)
        (image-nsfw-reveal-image-at-point)
      (image-nsfw-blur-image-at-point))))

;;;###autoload
(defun image-nsfw-check-image (file)
  "Classify image FILE and display its NSFW probability in the minibuffer."
  (interactive "fImage file to check: ")
  (let* ((res (image-nsfw--classify file nil))
         (nsfw (alist-get 'nsfw res 0.0))
         (normal (alist-get 'normal res 0.0))
         (flagged (image-nsfw--should-obscure-p res)))
    (message "[image-nsfw] %s => nsfw=%.2f%% normal=%.2f%% (%s)"
             (file-name-nondirectory file)
             (* 100.0 nsfw)
             (* 100.0 normal)
             (if flagged "NSFW - will obscure" "SAFE"))
    res))

;;;###autoload
(defun image-nsfw-clear-cache ()
  "Clear the in-memory NSFW classification cache."
  (interactive)
  (clrhash image-nsfw--cache)
  (message "[image-nsfw] Cache cleared"))

(defun image-nsfw--sync-advice ()
  "Install `create-image' advice when global or any local mode is active."
  (if (or image-nsfw-mode
          (cl-some (lambda (buf)
                     (buffer-local-value 'image-nsfw-local-mode buf))
                   (buffer-list)))
      (advice-add 'create-image :around #'image-nsfw--create-image-advice)
    (advice-remove 'create-image #'image-nsfw--create-image-advice)))

;;;###autoload
(defun image-nsfw-disable-in-buffer ()
  "Disable automatic NSFW filtering in the current buffer."
  (interactive)
  (setq-local image-nsfw-inhibit t)
  (when image-nsfw-local-mode
    (image-nsfw-local-mode -1))
  (message "[image-nsfw] Disabled in buffer %s" (buffer-name)))

;;;###autoload
(defun image-nsfw-enable-in-buffer ()
  "Re-enable automatic NSFW filtering in the current buffer."
  (interactive)
  (setq-local image-nsfw-inhibit nil)
  (unless image-nsfw-mode
    (image-nsfw-local-mode 1))
  (message "[image-nsfw] Enabled in buffer %s" (buffer-name)))

;;;###autoload
(defun image-nsfw-toggle-buffer ()
  "Toggle automatic NSFW filtering for the current buffer."
  (interactive)
  (if (image-nsfw--active-in-buffer-p)
      (image-nsfw-disable-in-buffer)
    (image-nsfw-enable-in-buffer)))

;;;###autoload
(define-minor-mode image-nsfw-local-mode
  "Buffer-local minor mode to detect and obscure NSFW images in this buffer.
Use this when you want NSFW filtering only in selected buffers or modes
(such as `eww-mode', `elfeed-show-mode', or Reddit/community buffers)
without enabling global `image-nsfw-mode'."
  :global nil
  :group 'image-nsfw
  :lighter " NSFW"
  (when image-nsfw-local-mode
    (setq-local image-nsfw-inhibit nil))
  (image-nsfw--sync-advice))

;;;###autoload
(define-minor-mode image-nsfw-mode
  "Global minor mode that automatically detects and obscures NSFW images."
  :global t
  :group 'image-nsfw
  :lighter " NSFW"
  (image-nsfw--sync-advice))

(provide 'image-nsfw)
;;; image-nsfw.el ends here
