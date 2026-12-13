.PHONY: test eval ablation data demo serve clean

test:
	python3 -m unittest discover -s tests -v

data:
	python3 evals/generate_data.py

eval:
	python3 evals/run_evals.py --split all --json-out evals/results.json

ablation:
	python3 evals/run_evals.py --split dev --ablation --json-out evals/ablation.json

demo:
	python3 -m recall.cli demo

serve:
	python3 -m recall.cli serve

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -f recall.db
