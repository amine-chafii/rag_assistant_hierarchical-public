"""
Initialisation du système de logs.

Chaque logger produit simultanément :
  - Un flux stdout (pour Streamlit et les terminaux interactifs)
  - Un fichier journalier dans logs/app_YYYYMMDD.log

Les loggers sont mis en cache par nom pour éviter les doublons de handlers.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

# Cache des loggers déjà initialisés (nom → logger)
_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str, log_dir: str = "./logs", level: str = "INFO") -> logging.Logger:
    """Retourne un logger configuré (stdout + fichier journalier).

    Args:
        name:    Nom du logger (typiquement __name__ du module appelant).
        log_dir: Répertoire de sortie des fichiers log (lu depuis config si disponible).
        level:   Niveau de log par défaut (INFO, DEBUG, WARNING, ERROR).
    """
    if name in _loggers:
        return _loggers[name]

    # Lecture du répertoire et du niveau depuis la config globale si disponible
    try:
        from core.config import get_config
        cfg = get_config()
        log_dir = cfg.get("pipeline", {}).get("log_dir", log_dir)
        level = cfg.get("pipeline", {}).get("log_level", level)
    except Exception:
        pass

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # Handler console
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        # Handler fichier journalier
        log_file = Path(log_dir) / f"app_{datetime.now().strftime('%Y%m%d')}.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    _loggers[name] = logger
    return logger
