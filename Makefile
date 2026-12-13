EMACS ?= emacs
CARGO ?= cargo
RUST_DIR := rust
MODEL_URL := https://huggingface.co/onnx-community/nsfw_image_detection-ONNX/resolve/main/onnx/model_quantized.onnx
DATA_DIR ?= $(HOME)/.emacs.d/image-nsfw
MODEL_PATH ?= $(DATA_DIR)/model_quantized.onnx

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  MOD_EXT := .dylib
  LIB_PREFIX := lib
else ifeq ($(OS),Windows_NT)
  MOD_EXT := .dll
  LIB_PREFIX :=
else
  MOD_EXT := .so
  LIB_PREFIX := lib
endif

BUILT_LIB := $(RUST_DIR)/target/release/$(LIB_PREFIX)image_nsfw_core$(MOD_EXT)
LOCAL_MOD := image-nsfw-core$(MOD_EXT)

.PHONY: all build model test test-rust test-elisp lint clean

all: build

build:
	cd $(RUST_DIR) && $(CARGO) build --release
	cp -f "$(BUILT_LIB)" "$(LOCAL_MOD)"

model:
	mkdir -p "$(dir $(MODEL_PATH))"
	curl -fsSL --retry 3 -o "$(MODEL_PATH).tmp" "$(MODEL_URL)"
	mv -f "$(MODEL_PATH).tmp" "$(MODEL_PATH)"
	@echo "Downloaded quantized ONNX model to $(MODEL_PATH)"

test-rust:
	cd $(RUST_DIR) && $(CARGO) test --lib

test-elisp: build
	$(EMACS) --batch -L . -L test -l ert -l test/image-nsfw-test.el -f ert-run-tests-batch-and-exit

lint:
	$(EMACS) --batch -L . --eval "(setq byte-compile-error-on-warn t)" -f batch-byte-compile image-nsfw.el

test: test-rust lint test-elisp

clean:
	cd $(RUST_DIR) && $(CARGO) clean
	rm -f image-nsfw-core.dylib image-nsfw-core.so image-nsfw-core.dll *.elc test/*.elc
