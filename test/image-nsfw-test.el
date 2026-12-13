;;; image-nsfw-test.el --- Tests for image-nsfw -*- lexical-binding: t; -*-

;; Author: Tim Lee <hwiorn@gmail.com>

;;; Commentary:
;; ERT unit and integration tests for `image-nsfw' and `image-nsfw-core'.

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'image-nsfw)

(defconst image-nsfw-test--sample-png-base64
  (concat
   "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAgElEQVR4nNXO"
   "QREAIAzAsFJdCEMYAhGxB9coyNrnUiZxEidxEidxEidxEidxEidxEidxEidx"
   "EidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidx"
   "EidxEidxEidxEidxEidxEidxEidxEidxEufvwNQDG6gB6HCDv28AAAAASUVO"
   "RK5CYII=")
  "A valid 64x64 solid PNG encoded in base64.")

(defun image-nsfw-test--sample-png-bytes ()
  "Return unibyte raw bytes for a valid 64x64 PNG."
  (base64-decode-string image-nsfw-test--sample-png-base64))

(defun image-nsfw-test--write-temp-png ()
  "Write sample 64x64 PNG to a temporary file and return its path."
  (let ((path (make-temp-file "image-nsfw-test-" nil ".png")))
    (let ((coding-system-for-write 'binary))
      (with-temp-file path
        (set-buffer-multibyte nil)
        (insert (image-nsfw-test--sample-png-bytes))))
    path))

(ert-deftest image-nsfw-test-platform-and-release-url ()
  "Platform target and release asset URL should be well-formed."
  (let ((pair (image-nsfw--platform-target)))
    (should (stringp (car pair)))
    (should (stringp (cdr pair)))
    (should (string-prefix-p "." (cdr pair))))
  (let ((image-nsfw-release-version "latest"))
    (should (string-match-p "/releases/latest/download/image-nsfw-core-"
                            (image-nsfw--release-asset-url))))
  (let ((image-nsfw-release-version "v0.2.0"))
    (should (string-match-p "/releases/download/v0\\.2\\.0/image-nsfw-core-"
                            (image-nsfw--release-asset-url))))
  (let ((image-nsfw-model 'mobilenet)
        (image-nsfw-model-file nil)
        (image-nsfw-model-url nil))
    (should (string-suffix-p "mobilenet_nsfw.onnx" (image-nsfw--resolved-model-path)))
    (should (string-match-p "fyko/nsfw" (image-nsfw--resolved-model-url))))
  (let ((image-nsfw-model 'vit-int8)
        (image-nsfw-model-file nil)
        (image-nsfw-model-url nil))
    (should (string-suffix-p "model_quantized.onnx" (image-nsfw--resolved-model-path)))
    (should (string-match-p "huggingface\\.co" (image-nsfw--resolved-model-url)))))

(ert-deftest image-nsfw-test-threshold-and-min-size ()
  "Threshold and minimum size gating should behave predictably."
  (let ((image-nsfw-threshold 0.60)
        (image-nsfw-min-size 48))
    (should-not (image-nsfw--should-obscure-p '((nsfw . 0.99) (width . 16) (height . 16))))
    (should-not (image-nsfw--should-obscure-p '((nsfw . 0.25) (width . 128) (height . 128))))
    (should (image-nsfw--should-obscure-p '((nsfw . 0.60) (width . 64) (height . 64))))
    (should (image-nsfw--should-obscure-p '((nsfw . 0.95) (width . 32) (height . 64))))))

(ert-deftest image-nsfw-test-exclusions ()
  "Vector image types, excluded modes, and excluded path regexps should be skipped."
  (let ((image-nsfw-mode t))
    (should (image-nsfw--excluded-p "icon.svg" 'svg nil))
    (with-temp-buffer
      (text-mode)
      (let ((image-nsfw-excluded-modes '(text-mode)))
        (should (image-nsfw--excluded-p "photo.png" 'png t))))
    (let ((tmp (image-nsfw-test--write-temp-png)))
      (unwind-protect
          (let ((image-nsfw-excluded-path-regexps '("image-nsfw-test-")))
            (should (image-nsfw--excluded-p tmp nil nil)))
        (delete-file tmp)))))

(ert-deftest image-nsfw-test-scoping-and-disable ()
  "Buffer-local mode, mode/URL allowlists, and per-buffer disable should work."
  ;; 1. Local mode activates even when global mode is OFF
  (unwind-protect
      (with-temp-buffer
        (image-nsfw-mode -1)
        (should-not (image-nsfw--active-in-buffer-p))
        (image-nsfw-local-mode 1)
        (should (image-nsfw--active-in-buffer-p))
        (should (advice-member-p #'image-nsfw--create-image-advice 'create-image))
        (image-nsfw-disable-in-buffer)
        (should-not (image-nsfw--active-in-buffer-p)))
    (image-nsfw-mode -1))

  ;; 2. Global mode with URL allowlist (e.g. Reddit & community sites only)
  (unwind-protect
      (with-temp-buffer
        (image-nsfw-mode 1)
        (setq-local eww-data (list :url "https://www.reddit.com/r/emacs/"))
        (let ((image-nsfw-included-url-regexps '("reddit\\.com" "dcinside\\.com")))
          (should (image-nsfw--active-in-buffer-p)))
        (setq-local eww-data (list :url "https://gnu.org/software/emacs/"))
        (let ((image-nsfw-included-url-regexps '("reddit\\.com" "dcinside\\.com")))
          (should-not (image-nsfw--active-in-buffer-p)))
        ;; 3. Per-buffer disable overrides global mode
        (image-nsfw-disable-in-buffer)
        (should-not (image-nsfw--active-in-buffer-p))
        (image-nsfw-toggle-buffer)
        (should (image-nsfw--active-in-buffer-p)))
    (image-nsfw-mode -1)))

(ert-deftest image-nsfw-test-mode-advice-lifecycle ()
  "Enabling and disabling `image-nsfw-mode' should manage `create-image' advice."
  (unwind-protect
      (progn
        (image-nsfw-mode 1)
        (should (advice-member-p #'image-nsfw--create-image-advice 'create-image))
        (image-nsfw-mode -1)
        (should-not (advice-member-p #'image-nsfw--create-image-advice 'create-image)))
    (image-nsfw-mode -1)))

(ert-deftest image-nsfw-test-native-module-obscure ()
  "Native Rust module should load and obscure PNG bytes in all styles."
  (let ((mod-path (image-nsfw--find-module-path)))
    (skip-unless mod-path)
    (unless (or image-nsfw--module-loaded (featurep 'image-nsfw-core))
      (module-load mod-path)
      (setq image-nsfw--module-loaded t))
    (should (stringp (image-nsfw-core-version)))
    (let ((raw (image-nsfw-test--sample-png-bytes)))
      (dolist (style '("blur" "pixelate" "solid"))
        (let ((out (image-nsfw-core-obscure-bytes raw style 12.0)))
          (should (stringp out))
          (should (> (length out) 8))
          ;; PNG magic header: \x89PNG\r\n\x1a\n
          (should (string= (substring out 0 8) "\x89PNG\r\n\x1a\n")))))))

(ert-deftest image-nsfw-test-create-image-and-toggle ()
  "End-to-end `create-image' interception and reveal/blur toggling should work."
  (let ((mod-path (image-nsfw--find-module-path)))
    (skip-unless mod-path)
    (unless (or image-nsfw--module-loaded (featurep 'image-nsfw-core))
      (module-load mod-path)
      (setq image-nsfw--module-loaded t))
    (let ((tmp (image-nsfw-test--write-temp-png)))
      (unwind-protect
          (cl-letf (((symbol-function 'image-type)
                     (lambda (_source &optional type _data-p) (or type 'png)))
                    ((symbol-function 'image-type-available-p)
                     (lambda (_type) t))
                    ((symbol-function 'image-nsfw-ensure-ready) (lambda () t))
                    ((symbol-function 'image-nsfw--inspect)
                     (lambda (target data-p)
                       (list (cons 'nsfw 0.92)
                             (cons 'normal 0.08)
                             (cons 'width 64)
                             (cons 'height 64)
                             (cons 'obscured (image-nsfw--obscure target data-p))))))
            (image-nsfw-mode 1)
            (let ((img (create-image tmp 'png nil :scale 1.0)))
              (should (consp img))
              (should (eq (car img) 'image))
              (should (plist-get (cdr img) :image-nsfw-obscured))
              (should (= (plist-get (cdr img) :image-nsfw-score) 0.92))
              (should (plist-get (cdr img) :image-nsfw-original))
              ;; Test toggling at point in a buffer
              (with-temp-buffer
                (insert (propertize "IMG" 'display img))
                (goto-char (point-min))
                (image-nsfw-toggle-image-at-point)
                (let ((revealed (get-text-property (point-min) 'display)))
                  (should (consp revealed))
                  (should-not (plist-get (cdr revealed) :image-nsfw-obscured)))
                (image-nsfw-toggle-image-at-point)
                (let ((reblurred (get-text-property (point-min) 'display)))
                  (should (consp reblurred))
                  (should (plist-get (cdr reblurred) :image-nsfw-obscured))))))
        (image-nsfw-mode -1)
        (delete-file tmp)))))

(ert-deftest image-nsfw-test-real-quantized-model-inference ()
  "When the quantized ONNX model is available, real inference should return valid scores."
  (let ((mod-path (image-nsfw--find-module-path))
        (model-path (or (getenv "IMAGE_NSFW_TEST_MODEL")
                        (image-nsfw--resolved-model-path))))
    (skip-unless (and mod-path model-path (file-readable-p model-path)))
    (let ((image-nsfw-model-file model-path)
          (image-nsfw-auto-download nil))
      (image-nsfw-clear-cache)
      (let* ((raw (image-nsfw-test--sample-png-bytes))
             (res (image-nsfw--classify raw t))
             (nsfw (alist-get 'nsfw res))
             (normal (alist-get 'normal res)))
        (should (numberp nsfw))
        (should (numberp normal))
        (should (< (abs (- (+ nsfw normal) 1.0)) 0.001))
        (should (= (alist-get 'width res) 64))
        (should (= (alist-get 'height res) 64))))))

(provide 'image-nsfw-test)
;;; image-nsfw-test.el ends here
