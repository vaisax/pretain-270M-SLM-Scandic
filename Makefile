# simple makefile for common tasks

.PHONY: install test clean train generate

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	pytest tests/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf build/ dist/ *.egg-info/
	rm -f *.pt *.log *.json

train:
	python scripts/train.py

train-debug:
	python scripts/train.py --debug

train-small:
	python scripts/train.py --model-size small --debug

generate:
	python scripts/generate.py

format:
	black .

lint:
	flake8 .