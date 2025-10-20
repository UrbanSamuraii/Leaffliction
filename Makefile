SHELL := /bin/bash
DC := docker compose
SVC := leaffliction

PY := python3
PIP=pip
SRC_DIR := .
VENV=.venv
ACTIVATE=. $(VENV)/bin/activate;

# The URL to the dataset
ASSET_URL := https://cdn.intra.42.fr/document/document/17547/leaves.zip
DATA_ZIP := leaves.zip
DATA_DIR := leaves
AUG_DIR := augmented_directory

help:
	@echo "Usage:"
	@echo "  make install      - install the project"
	@echo
	@echo "Dataset:"
	@echo "  make data         - download and unzip the dataset -> ./$(DATA_DIR)"
	@echo
	@echo "Local (sans Docker):"
	@echo "  make start        - run the project"
	@echo "  make clean        - remove the cache files (__pycache__)"
	@echo "  make fclean       - remove the virtual env and the datasets"
	@echo "  make re           - fclean + install"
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
	@mkdir -p $(DATA_DIR)
	@unzip -q -o "$(DATA_ZIP)" -d ./$(DATA_DIR)
	@test -d "$(DATA_DIR)" && echo "dataset ready in ./$(DATA_DIR)"

# ---------------- LOCAL ----------------
venv:
	@test -d $(VENV) || $(PY) -m venv $(VENV)
	@echo "venv ready: $(VENV)"

install: venv
	@$(ACTIVATE) $(PIP) install -U pip && $(PIP) install -r requirements.txt

start:
	@$(ACTIVATE) $(PY) srcs/main.py

freeze:
	@$(ACTIVATE) $(PIP) freeze > requirements.txt

# ---------------- MODEL ----------------

separator:
	$(PY) srcs/cli/separator.py ./$(DATA_DIR)/image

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

clean:
	find $(SRC_DIR) -type d -name "__pycache__" -prune -exec rm -rf {} \; || true

fclean: clean
	@rm -rf $(VENV) $(DATA_ZIP) $(DATA_DIR) $(AUG_DIR)

re: fclean install

.PHONY: help data venv install start freeze up sh down drun clean fclean re
