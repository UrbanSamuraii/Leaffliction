SHELL := /bin/bash
DC := docker compose
SVC := leaffliction

PY := python3
PIP=pip
SRC_DIR := ./srcs
VENV=.venv
ACTIVATE=. $(VENV)/bin/activate;

# The URL to the dataset
ASSET_URL := https://cdn.intra.42.fr/document/document/42144/leaves.zip
DATA_ZIP  := leaves.zip
TMP_DIR   := .tmp_leaves
APPLE_DIR := $(SRC_DIR)/Apple
GRAPE_DIR := $(SRC_DIR)/Grape
AUG_DIR :=  $(SRC_DIR)/augmented_directory

BLUE=\033[1;36m
WHILE=\033[0m

help:
	@echo "Usage:"
	@echo "  make install      - install the project"
	@echo "  make lint-check   - checking the norminette_python"
	@echo
	@echo "Dataset:"
	@echo "  make data         - download and unzip the dataset -> ./Apple and ./Grape"
	@echo
	@echo "Local (sans Docker):"
	@echo "  make start        - run the project"
	@echo "  make clean        - remove the cache files (__pycache__)"
	@echo "  make fclean       - remove the virtual env and the datasets"
	@echo "  make re           - fclean + install"
	@echo
	@echo "Docker:"
	@echo "  make up           - build & run container (detached)"
	@echo "  make sh           - open bash inside a container"
	@echo "  make down         - stop and delete the container"
	@echo "  drun CMD='python srcs/main.py' - run command inside container"
	@echo

# ---------------- DATA ----------------

data:
	@if [ ! -f "$(DATA_ZIP)" ]; then \
		echo "downloading dataset..."; \
		curl -L "$(ASSET_URL)" -o "$(DATA_ZIP)"; \
	fi
	@echo "preparing layout ./Apple and ./Grape..."
	@rm -rf $(TMP_DIR)
	@mkdir -p $(TMP_DIR) $(APPLE_DIR) $(GRAPE_DIR)
	@unzip -q -o "$(DATA_ZIP)" -d $(TMP_DIR)
	@IMAGES_DIR=$$(find "$(TMP_DIR)" -type d -name images -print -quit); \
	if [ -z "$$IMAGES_DIR" ]; then \
		echo "Error: images/ not found inside zip"; exit 1; \
	fi; \
	shopt -s nullglob; \
	for d in "$$IMAGES_DIR"/Apple_*; do \
		b=$${d##*/}; \
		lower=$$(echo "$$b" | tr '[:upper:]' '[:lower:]'); \
		mv -f "$$d" "$(APPLE_DIR)/$$lower"; \
	done; \
	for d in "$$IMAGES_DIR"/Grape_*; do \
		b=$${d##*/}; \
		lower=$$(echo "$$b" | tr '[:upper:]' '[:lower:]'); \
		mv -f "$$d" "$(GRAPE_DIR)/$$lower"; \
	done; \
	shopt -u nullglob
	@rm -rf $(TMP_DIR)
	@echo "Done. Folders ready: ./Apple and ./Grape"

data-clean:
	@rm -rf $(APPLE_DIR) $(GRAPE_DIR) $(TMP_DIR) $(DATA_ZIP)
	@echo "removed ./Apple and ./Grape and $(DATA_ZIP)"

# ---------------- LOCAL ----------------
venv:
	@test -d $(VENV) || $(PY) -m venv $(VENV)
	@echo "venv ready: $(VENV)"

install: venv
	@$(ACTIVATE) $(PIP) install -U pip && $(PIP) install -r requirements.txt
	@$(MAKE) lint-install

# start:
# 	@$(ACTIVATE) $(PY) srcs/main.py
start:
	@$(ACTIVATE) streamlit run srcs/main.py --server.headless=true --server.port=8501

freeze:
	@$(ACTIVATE) $(PIP) freeze > requirements.txt

# ---------------- LINT ----------------

lint-install:
	@$(ACTIVATE) $(PIP) install flake8
	@if ! grep -q "alias norminette_python=" ~/.bashrc; then \
		echo "alias norminette_python='$(VENV)/bin/flake8 $(SRC_DIR)'" >> ~/.bashrc; \
		echo "flake8 installed and alias 'norminette_python' added to ~/.bashrc"; \
	else \
		echo "flake8 already installed and alias exists."; \
	fi
	@echo -e "Reload your shell or run: $(BLUE)source ~/.bashrc$(WHILE)"

lint-check:
	@$(ACTIVATE) $(VENV)/bin/flake8 $(SRC_DIR) || true

# ---------------- MODEL ----------------

separator:
	@$(ACTIVATE) $(PY) srcs/leaffliction/separator.py

augmentation:
	@$(ACTIVATE) $(PY) srcs/leaffliction/augmentation.py

train:
# for mac "/Applications/Python\ 3.11/Install\ Certificates.command" - в терминале, либо
# 	@$(ACTIVATE) SSL_CERT_FILE=$$($(PY) -c 'import certifi; print(certifi.where())')
	@$(ACTIVATE) $(PY) srcs/leaffliction/train.py

predict:
	@if [ -z "$(IMG)" ]; then \
		echo "Usage: make predict IMG=srcs/test_images/Unit_test2/Grape_spot.JPG"; \
	else \
		$(ACTIVATE) $(PY) srcs/predict.py $(IMG) || true; \
	fi

# dist:
# 	@if [ -z "$(ROOT)" ]; then \
# 		echo "Usage: make dist ROOT=./srcs/<augmented_directory>"; \
# 		echo "ex: ROOT=./srcs/Apple SAVE=./srcs/data/out_charts --no-print-directory"; \
# 	else \
# 		$(ACTIVATE) $(PY) srcs/Distribution.py $(ROOT) $(if $(SAVE),--save $(SAVE),) || true; \
# 	fi

dist:
	@if [ -z "$(ROOT)" ]; then \
		echo "Usage: make dist ROOT=./srcs/<augmented_directory>"; \
		echo "ex: ROOT=./srcs/Apple SAVE=./srcs/data/out_charts --no-print-directory"; \
	else \
		$(ACTIVATE) $(PY) srcs/Distribution.py $(ROOT) \
			$(if $(SAVE),--save $(SAVE),) \
			$(if $(NO_SHOW),--no-show,) || true; \
	fi

# лучше тестировать через source .venv/bin/activate. make работает, но я не могу настроить здесь точное сохранение файлов
augment:
	@if [ -z "$(ROOT)" ]; then \
		echo "Usage: make augment ROOT=./srcs/<image_or_dir>"; \
		echo "ex: ROOT=./srcs/Apple/apple_healthy/image\ \(1\).JPG"; \
	else \
		$(ACTIVATE) $(PY) srcs/Augmentation.py $(ROOT) || true; \
	fi
    
# test:
# 	$(ACTIVATE) pytest -q

# test-augment:
# 	$(ACTIVATE) pytest -q tests/test_augment.py

# test-cli:
# 	$(ACTIVATE) pytest -q tests/test_cli_augmentation.py

# ---------------- DOCKER ----------------
up:
	$(DC) up -d --build

sh:
	$(DC) exec $(SVC) bash

down:
	$(DC) down

#эта команда запустакт отдельные файлы с докером, пример можно найти в редми
drun:
	@if [ -z "$(CMD)" ]; then \
		echo "Usage ex: make drun CMD='python3 srcs/main.py'"; \
		exit 1; \
	fi
	$(DC) exec $(SVC) bash -lc "$(CMD)"

# ---------------- GENERAL ----------------
clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} \; || true

fclean: clean
	@rm -rf $(VENV) $(AUG_DIR) \
			$(SRC_DIR)/data
	@$(MAKE) data-clean

re: fclean install

.PHONY: help \
		data venv install start freeze \
		lint-install lint-check \
		separator augmentation train predict \
		up sh down drun \
		clean fclean re
