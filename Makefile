SHELL := /bin/bash

PIP := pip
PY := python3
VENV := .venv
SRC_DIR := ./srcs
ACTIVATE := . $(VENV)/bin/activate;
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
APPLE_SILICON := 0
ifeq ($(UNAME_S),Darwin)
ifeq ($(UNAME_M),arm64)
APPLE_SILICON := 1
endif
endif
TRAIN_DEVICE_ENV :=
ifeq ($(APPLE_SILICON),1)
TRAIN_DEVICE_ENV := TORCH_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1
endif

# Dataset info
ASSET_URL := https://cdn.intra.42.fr/document/document/42144/leaves.zip
DATA_ZIP := leaves.zip
TMP_DIR := .tmp_leaves
APPLE_DIR := $(SRC_DIR)/Apple
GRAPE_DIR := $(SRC_DIR)/Grape
AUG_DIR := $(SRC_DIR)/augmented_directory

BLUE = \033[1;36m
WHITE = \033[0m

help:
	@echo "Usage:"
	@echo "  make install      - install project dependencies"
	@echo "  make lint-check   - run flake8 style check"
	@echo
	@echo "Dataset:"
	@echo "  make data         - download & prepare dataset (Apple/Grape)"
	@echo "  make data-clean   - remove dataset files"
	@echo
	@echo "Local:"
	@echo "  make start        - run Streamlit app"
	@echo "  make clean        - remove cache files"
	@echo "  make fclean       - remove venv and datasets"
	@echo "  make re           - reinstall everything"
	@echo

# ---------------- DATA ----------------
data:
	@if [ ! -f "$(DATA_ZIP)" ]; then \
		echo "Downloading dataset..."; \
		curl -L "$(ASSET_URL)" -o "$(DATA_ZIP)"; \
	fi
	@echo "Preparing directories: Apple and Grape..."
	@rm -rf $(TMP_DIR) $(APPLE_DIR) $(GRAPE_DIR)
	@mkdir -p $(TMP_DIR) $(APPLE_DIR) $(GRAPE_DIR)
	@unzip -q -o "$(DATA_ZIP)" -d $(TMP_DIR)
	@IMAGES_DIR=$$(find "$(TMP_DIR)" -type d -name images -print -quit); \
	if [ -z "$$IMAGES_DIR" ]; then \
		echo "Error: images/ directory not found inside zip"; exit 1; \
	fi; \
	for type in Apple Grape; do \
		target_dir="$(SRC_DIR)/$$type"; \
		for d in "$$IMAGES_DIR"/$${type}_*; do \
			[ -d "$$d" ] || continue; \
			lower=$$(basename "$$d" | tr '[:upper:]' '[:lower:]'); \
			mv -f "$$d" "$$target_dir/$$lower"; \
		done; \
	done
	@rm -rf $(TMP_DIR)
	@echo "Dataset ready in $(APPLE_DIR) and $(GRAPE_DIR)"

data-clean:
	@rm -rf $(APPLE_DIR) $(GRAPE_DIR) $(TMP_DIR) $(DATA_ZIP)
	@echo "Removed Apple, Grape, and dataset zip"

# ---------------- LOCAL ----------------
venv:
	$(PY) -m venv $(VENV)
	@echo "venv ready: $(VENV)"

install: venv
	@$(ACTIVATE) $(PIP) install -U pip && $(PIP) install -r requirements.txt
	@$(MAKE) lint-install

# remove when at prod
freeze:
	@$(ACTIVATE) $(PIP) freeze > requirements.txt

# ---------------- LINT ----------------
lint-install:
	@$(ACTIVATE) $(PIP) install flake8
	@if ! grep -q "alias norminette_python=" ~/.bashrc; then \
		echo "alias norminette_python='$(VENV)/bin/flake8 $(SRC_DIR)'" >> ~/.bashrc; \
		echo "flake8 installed and alias added to ~/.bashrc"; \
	else \
		echo "flake8 already installed and alias exists."; \
	fi
	@echo -e "Reload your shell or run: $(BLUE)source ~/.bashrc$(WHITE)"

lint-check:
	@$(ACTIVATE) $(VENV)/bin/flake8 $(SRC_DIR) || true

# ---------------- MODEL ----------------
train:
	@if [ "$(APPLE_SILICON)" = "1" ]; then \
		echo "Apple Silicon detected — enabling MPS backend."; \
	fi
	@if [ -z "$(DATASET)" ]; then \
		echo "Usage: make train DATASET=<dataset_name>"; \
		echo "Running with default dataset: Grape"; \
		$(ACTIVATE) $(TRAIN_DEVICE_ENV) $(PY) $(SRC_DIR)/train.py $(GRAPE_DIR) || true; \
	else \
		$(ACTIVATE) $(TRAIN_DEVICE_ENV) $(PY) $(SRC_DIR)/train.py $(SRC_DIR)/$(DATASET) || true; \
	fi

predict:
	@if [ -z "$(IMG)" ]; then \
		echo "Usage: make predict IMG=srcs/Apple/apple_healthy/image\ \(1\).JPG"; \
	else \
		$(ACTIVATE) $(PY) $(SRC_DIR)/predict.py $(IMG) || true; \
	fi

dist:
	@if [ -z "$(ROOT)" ]; then \
		echo "Usage: make dist ROOT=./srcs/<augmented_directory>"; \
	else \
		$(ACTIVATE) $(PY) $(SRC_DIR)/Distribution.py $(ROOT) \
			$(if $(SAVE),--save $(SAVE),) $(if $(NO_SHOW),--no-show,) || true; \
	fi

augment:
	@if [ -z "$(ROOT)" ]; then \
		echo "Usage: make augment ROOT=./srcs/<image_or_dir>"; \
	else \
		$(ACTIVATE) $(PY) $(SRC_DIR)/Augmentation.py $(ROOT) || true; \
	fi

# ----------------  START  ----------------
start:
	@$(ACTIVATE) streamlit run srcs/main.py --server.headless=true --server.port=8501

# ---------------- GENERAL ----------------
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + || true

fclean: clean
	@rm -rf $(VENV) $(AUG_DIR) $(SRC_DIR)/data
	@$(MAKE) data-clean

re: fclean install

.PHONY: help data data-clean venv install freeze \
	lint-install lint-check \
	train predict dist augment \
	start \
	clean fclean re
