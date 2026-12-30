GGUF_DIR ?= models/gguf
GGUF_MODELS ?=
OMNI_VENV ?= $(HOME)/.cache/asr-omni-venv
PYTHON_SOURCES := models_recommendation.py render_index_local.py render_tables.py eval_common asr embeddings llm jev

.PHONY: render-local recommendation format format-check publish-check unit-test data-validation llm-download-ggufs

render-local:
	-uv run --project llm python -m llm.summarize_results > /dev/null
	-uv run --project asr python -m asr.summarize_results > /dev/null
	-uv run --project embeddings python -m embeddings.summarize_results > /dev/null
	-python3 -m jev.summarize_results > /dev/null
	-uv run --with jinja2 render_tables.py
	-uv run render_index_local.py

recommendation:
	uv run --project llm python models_recommendation.py $(RECOMMENDATION_ARGS)

format:
	cd llm && uv run ruff format $(addprefix ../,$(PYTHON_SOURCES))

format-check:
	cd llm && uv run ruff format --check $(addprefix ../,$(PYTHON_SOURCES))

publish-check:
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python -m llm.summarize_results --json-norm /tmp/llms.json --html /tmp/llms-summary.html
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python -m asr.summarize_results --json-out /tmp/asrs.json
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python -m embeddings.summarize_results --json-out /tmp/embeddings.json
	PYTHONPATH=$(CURDIR) python3 -m jev.summarize_results --json-out /tmp/jevs.json
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python models_recommendation.py --memory 8 16 32 --format json --output /tmp/llms_recommendations.json
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python models_recommendation.py --category asr --memory 8 16 32 --format json --output /tmp/asrs_recommendations.json
	PYTHONPATH=$(CURDIR) uv run --with jinja2 python models_recommendation.py --category embeddings --memory 8 16 32 --format json --output /tmp/embeddings_recommendations.json

unit-test:
	cd llm && PYTHONPATH=.. uv run --with pytest python -m pytest tests ../jev/tests --ignore=tests/data_validation --ignore=../jev/tests/data_validation

data-validation:
	cd llm && PYTHONPATH=.. uv run --with pytest python -m pytest --import-mode=importlib tests/data_validation ../asr/tests/data_validation ../jev/tests/data_validation

llm-download-ggufs:
	cd llm && uv run python download_ggufs.py --output-dir "$(abspath $(GGUF_DIR))" --presets-file "$(abspath $(GGUF_DIR))/presets.ini" $(if $(GGUF_MODELS),--models $(GGUF_MODELS),) $(if $(GGUF_INCLUDE_QUANTIZED_ANALYSIS),--include-quantized-analysis,)

.PHONY: llm-eval asr-eval embeddings-eval asr-prepare jev-eval asr-omni-setup asr-benchmark

asr-omni-setup:
	uv venv --allow-existing -p 3.12 $(OMNI_VENV)
	uv pip install --python $(OMNI_VENV)/bin/python \
		--extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cpu \
		--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
		torch==2.8.0+cpu torchaudio==2.8.0+cpu fairseq2==0.6 fairseq2n==0.6+cpu omnilingual-asr==0.2.0 \
		'numpy>=1.26,<2' 'pyarrow<21' soundfile jiwer tqdm

asr-benchmark:
	cd asr && OMNI_PYTHON=$(OMNI_VENV)/bin/python .venv/bin/python -u benchmark.py $(ASR_ARGS)

llm-eval:
	cd llm && uv run python run_evals.py $(LLM_ARGS)

asr-eval:
	cd asr && uv run python run_evals.py $(ASR_ARGS)

embeddings-eval:
	cd embeddings && uv run python run_evals.py $(EMBEDDINGS_ARGS)

asr-prepare:
	cd asr && uv run python dataset_preparation.py
	cd asr && uv run python openslr69_dataset_preparation.py

jev-eval:
	python3 -m jev.run_evals $(JEV_ARGS)
