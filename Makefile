PYTHON ?= python

.PHONY: up bench parity memory decode plot test clean

up:
	docker compose up --build --abort-on-container-exit

bench:
	$(PYTHON) bench.py --all
	$(PYTHON) scripts/plot_results.py

parity:
	$(PYTHON) bench.py --parity

memory:
	$(PYTHON) bench.py --memory

decode:
	$(PYTHON) bench.py --decode

plot:
	$(PYTHON) scripts/plot_results.py

test:
	$(PYTHON) -m pytest -v tests

clean:
	rm -f results/*.csv results/*.png results/config_used.json
