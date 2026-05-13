# ──────────────────────────────────────────────────────────────────────────────
# RAG Assistant Hierarchical — Makefile
# ──────────────────────────────────────────────────────────────────────────────

.PHONY: help install run clean clean-data clean-logs setup check

# Affichage de l'aide par défaut
help:
	@echo ""
	@echo "RAG Assistant Hierarchical — Commandes disponibles"
	@echo "────────────────────────────────────────────────────"
	@echo "  make install      Installe les dépendances Python"
	@echo "  make setup        Installation complète + copie du .env.example"
	@echo "  make run          Lance l'application Streamlit"
	@echo "  make check        Vérifie la configuration (clé API, Tesseract)"
	@echo "  make clean        Supprime les fichiers cache Python"
	@echo "  make clean-data   Supprime ChromaDB, Markdown et fichiers temporaires"
	@echo "  make clean-logs   Supprime les fichiers de log"
	@echo ""

# Installation des dépendances
install:
	pip install -r requirements.txt

# Configuration initiale complète
setup: install
	@if not exist .env (copy .env.example .env && echo ".env créé depuis .env.example — renseignez vos clés.") else (echo ".env déjà présent.")
	@if not exist data\chromadb (mkdir data\chromadb)
	@if not exist data\markdown (mkdir data\markdown)
	@if not exist data\temp (mkdir data\temp)
	@if not exist logs (mkdir logs)
	@echo ""
	@echo "Installation terminée. Éditez le fichier .env avant de lancer l'application."

# Lancement de l'application
run:
	streamlit run app.py

# Vérification de la configuration
check:
	@python -c "from core.config import get_config; cfg = get_config(); \
	key = cfg['openai'].get('api_key',''); \
	tcmd = cfg.get('ocr',{}).get('tesseract_cmd',''); \
	print('Clé OpenAI :', key[:8]+'...' if key else 'MANQUANTE ⚠️'); \
	print('Tesseract  :', tcmd if tcmd else 'non configuré (optionnel)')"

# Nettoyage des fichiers Python compilés
clean:
	@for /r %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d" 2>nul
	@del /s /q *.pyc 2>nul
	@echo "Cache Python nettoyé."

# Suppression des données générées (ChromaDB, Markdown, temp)
clean-data:
	@echo "Suppression des données indexées..."
	@if exist data\chromadb rmdir /s /q data\chromadb
	@if exist data\markdown rmdir /s /q data\markdown
	@if exist data\temp rmdir /s /q data\temp
	@mkdir data\chromadb
	@mkdir data\markdown
	@mkdir data\temp
	@echo "Données supprimées et répertoires recréés."

# Suppression des fichiers de log
clean-logs:
	@if exist logs del /q logs\*.log
	@echo "Logs supprimés."
