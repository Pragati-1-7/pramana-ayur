.PHONY: install run test eval ayurparam docker lint
install:      ## install core deps
	pip install -r requirements.txt
run:          ## start API + UI on :8000
	python -m pramana --port 8000
ayurparam:    ## pull AyurParam (Q4_K_M GGUF) into Ollama
	ollama pull hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M
test:
	python -m pytest -q tests
eval:         ## reproduce all metrics -> eval/results.md
	python -m eval.run_eval
eval-llm:     ## eval with AyurParam in the loop
	python -m eval.run_eval --llm
docker:
	docker compose up --build
lint:
	ruff check pramana eval tests
