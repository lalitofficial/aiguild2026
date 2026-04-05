PYTHON_BIN ?= python3.12
VENV_PYTHON := .venv/bin/python

.PHONY: venv install check jupyter backtest

venv:
	$(PYTHON_BIN) -m venv .venv

install:
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -r requirements.txt

check:
	$(VENV_PYTHON) -m pip check

jupyter:
	$(VENV_PYTHON) -m jupyter lab

backtest:
	PYTHONPATH=src $(VENV_PYTHON) -m ai_guild_app_26.notebook_backtester
