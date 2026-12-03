.PHONY: help install clean-data normalize experiments train evaluate readme all test app api bot

help:
	@echo "Healthcare Price Intelligence — targets"
	@echo ""
	@echo "  make install      install Python dependencies"
	@echo "  make all          full pipeline: clean -> normalize -> experiments -> train -> evaluate -> readme"
	@echo "  make clean-data   raw files -> cleaned unified dataset"
	@echo "  make normalize    service normalization + canonical IDs"
	@echo "  make experiments  model x validation-regime grid (slow)"
	@echo "  make train        fit the final model and save artifacts"
	@echo "  make evaluate     regenerate every report and figure"
	@echo "  make readme       regenerate README.md from computed results"
	@echo "  make test         run the test suite"
	@echo ""
	@echo "  make app          streamlit analyst UI"
	@echo "  make api          FastAPI service (landing page + Mini App + docs)"
	@echo "  make bot          Telegram bot (needs TELEGRAM_BOT_TOKEN)"

install:
	pip install -r requirements.txt

clean-data:
	python -m src.cleaning.pipeline

normalize:
	python -m src.matching.pipeline

experiments:
	python -m src.models.experiments

train:
	python train.py

evaluate:
	python evaluate.py

readme:
	python make_readme.py

all: clean-data normalize experiments train evaluate readme
	@echo "Pipeline complete."

test:
	pytest

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

bot:
	python app/telegram_bot.py
