.PHONY: install test lint samples reproduce

install:            ## dépendances exactes testées (PyTorch CPU)
	pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu

test:               ## 23 tests sur CPU
	python -m pytest -q

lint:
	ruff check .

samples:            ## 10 000 images du modèle rendu (EMA + OBRS K = 10) dans samples/, ~10 s sur CPU
	python generate.py --batch_size 2048

reproduce: samples  ## + FID, précision, rappel et KL dans l'espace CNN (télécharge MNIST test)
	python evaluate.py samples --space cnn --no_save
