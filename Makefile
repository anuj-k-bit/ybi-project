.PHONY: run test bench price api ui app

IMAGE ?= bondengine:latest
BONDS ?= data/sample/bonds.csv
QUOTES ?= data/sample/quotes.csv
CURVE ?=
HOLIDAYS ?=
OUT ?= out/results.csv
HOST ?= 127.0.0.1
PORT ?= 8000
UI_PORT ?= 8501

run:
	docker build -t $(IMAGE) .
	docker run --rm --network=none $(IMAGE)

test:
	uv sync --frozen --all-groups
	uv run --all-groups pytest -q

bench:
	uv run python benchmarks/bench.py

price:
	uv run python -m bondengine price --bonds "$(BONDS)" --quotes "$(QUOTES)" $(if $(CURVE),--curve "$(CURVE)") $(if $(HOLIDAYS),--holidays "$(HOLIDAYS)") --out "$(OUT)"

api:
	uv run --group app uvicorn bondengine_api.main:create_app --factory --host $(HOST) --port $(PORT)

ui:
	uv run --group app streamlit run src/bondengine_ui/app.py --server.address $(HOST) --server.port $(UI_PORT)

app:
	uv run --group app python -m bondengine_ui.runner
