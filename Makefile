.PHONY: demo install test train tournament reports dashboard clean

PY := python3

demo: install test train tournament reports dashboard

install:
	$(PY) -m pip install -e ".[dashboard,dev]"

test:
	$(PY) -m pytest

train:
	$(PY) scripts/train_cfr.py --iters 1500

tournament:
	$(PY) scripts/run_tournament.py --hands 10000 --log

reports:
	$(PY) scripts/generate_report.py
	$(PY) scripts/analyze_strategy.py

dashboard:
	streamlit run dashboard/app.py

clean:
	rm -rf data/ .pytest_cache/ src/*.egg-info **/__pycache__
