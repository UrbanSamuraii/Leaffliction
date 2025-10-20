# --- paths ---
SHELL := /bin/bash
DC := docker compose
SVC := leaffliction
python := python3
PIP=pip
SRC_DIR := .
VENV=.venv
ACTIVATE=. $(VENV)/bin/activate;

# The URL to the dataset
ASSET_URL := https://cdn.intra.42.fr/document/document/17547/leaves.zip
DATA_DIR := data

help:
	@echo "Usage: make [target]"
	@echo "Targets:"
	@echo "  venv        Create venv"
	@echo "  start:      Run the project"
	@echo "  install:    Install the project"
	@echo "  freeze:     Freeze the dependencies"
	@echo "  fclean:     Remove the virtual environment and the datasets"
	@echo "  clean:      Remove the cache files"
	@echo "  re:         Reinstall the project"
	@echo "  phony:      Run the phony targets"

help_docker:
	@echo "Targets:"
	@echo "  make up:     build & run container"
	@echo "  make sh:     open shell unside container"
	@echo "  make down:   stop & remove container"

up:
	$(DC) up -d --build

sh:
	$(DC) exec $(SVC) bash

down:
	$(DC) down

fclean: clean
	rm -rf bin/ include/ lib/ lib64 pyvenv.cfg share/ etc/ $(VENV_DIR)

clean:
	rm -rf ${SRC_DIR}/__pycache__ */**/**/__pycache__ */**/__pycache__ */__pycache__

re: fclean install

phony: install fclean clean re help