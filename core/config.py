"""
Chargement de la configuration et initialisation du client OpenAI.

Ordre de priorité pour les variables sensibles :
  1. Variables d'environnement (système ou fichier .env)
  2. Valeurs du fichier config/settings.yaml

Le fichier .env ne surcharge PAS les variables déjà définies dans l'environnement
système, ce qui permet un déploiement propre en CI/CD sans collision.
"""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
import httpx
from openai import OpenAI

# Racine du projet (parent du dossier core/)
_PROJECT_ROOT = Path(__file__).parent.parent
_config: dict | None = None


def load_env() -> None:
    """Charge le fichier .env sans écraser les variables système existantes."""
    env_file = _PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def get_config() -> dict:
    """Retourne la configuration globale (singleton — chargée une seule fois)."""
    global _config
    if _config is not None:
        return _config

    load_env()

    cfg_path = _PROJECT_ROOT / "config" / "settings.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        _config = yaml.safe_load(f)

    # Injection de la clé API OpenAI depuis l'environnement
    _config.setdefault("openai", {})["api_key"] = os.getenv("OPENAI_API_KEY", "")

    # Chemin Tesseract : priorité à TESSERACT_CMD dans .env, fallback sur le YAML
    tesseract_env = os.getenv("TESSERACT_CMD", "")
    if tesseract_env:
        _config.setdefault("ocr", {})["tesseract_cmd"] = tesseract_env

    # Résolution du chemin ChromaDB relatif à la racine du projet
    chroma_path = _config["chromadb"]["persist_path"]
    if not Path(chroma_path).is_absolute():
        _config["chromadb"]["persist_path"] = str((_PROJECT_ROOT / chroma_path).resolve())

    return _config


def get_openai_client() -> OpenAI:
    """Instancie le client OpenAI avec support du proxy d'entreprise (optionnel).

    Le proxy est lu depuis les variables d'environnement standard :
    HTTPS_PROXY, HTTP_PROXY (insensible à la casse).
    """
    cfg = get_config()
    api_key = cfg["openai"]["api_key"]

    proxy_url = (
        os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")
        or os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
    )
    http_client = httpx.Client(proxy=proxy_url) if proxy_url else None

    return OpenAI(api_key=api_key, http_client=http_client)
