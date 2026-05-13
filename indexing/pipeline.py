"""
Pipeline d'indexation — orchestration des 9 étapes de traitement documentaire.

Étapes :
  1. Parsing PDF           — extraction du texte et des images (PyMuPDF)
  2. Analyse visuelle      — description des figures/tableaux via GPT-4o Vision (optionnel)
  3. OCR                   — Tesseract sur les pages scannées
  4. Nettoyage             — suppression des artefacts, anonymisation PII (optionnel)
  5. Chunking sémantique   — découpage en chunks avec métadonnées section_path
  6. Export Markdown        — sauvegarde structurée pour audit
  7. Enrichissement LLM    — reformulation des chunks courts/denses (optionnel)
  8. Indexation chunks     — écriture dans ChromaDB (collection documents)
  9. Indexation sections   — écriture dans ChromaDB (collection sections hiérarchiques)
"""

from typing import Callable, Optional

from indexing.ingest.document_loader import DocumentMeta
from indexing.parsing.pdf_parser import extract_pages
from indexing.parsing.ocr_processor import run_ocr_on_pages
from indexing.vision.image_describer import describe_images_in_pages
from indexing.cleaning.text_cleaner import clean_pages
from indexing.chunking.semantic_chunker import chunk_document
from indexing.export.markdown_exporter import export_markdown
from indexing.section_builder import build_sections
from retrieval.vector_store import VectorStore
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)


def run_pipeline(
    documents: list,
    enrichment_enabled: bool = False,
    vision_enabled: Optional[bool] = None,
    progress_callback: Optional[Callable] = None,
) -> dict:
    """
    Orchestre le pipeline d'indexation pour une liste de DocumentMeta.

    Args:
        documents:          Liste de DocumentMeta à traiter.
        enrichment_enabled: Active l'enrichissement LLM des chunks.
        vision_enabled:     Override runtime pour la vision (None = lire le YAML).
        progress_callback:  Fonction(doc_name, step_label, fraction_0_to_1) appelée à chaque étape.

    Returns:
        Dictionnaire {filename: {"status", "chunks", "sections", "md_path"}}
    """
    cfg = get_config()
    store = VectorStore()

    # Résolution de l'activation vision : override runtime prioritaire sur le YAML
    _vision_cfg_enabled = cfg.get("vision", {}).get("enabled", True)
    _vision_active = vision_enabled if vision_enabled is not None else _vision_cfg_enabled

    # Activation du mode hiérarchique (index sections en plus des chunks)
    hr_cfg = cfg.get("hierarchical_retrieval", {})
    _hierarchical_active = hr_cfg.get("enabled", True)

    section_store = None
    if _hierarchical_active:
        from retrieval.section_store import SectionStore
        section_store = SectionStore()

    enricher = None
    if enrichment_enabled:
        from indexing.enrichment.openai_enricher import OpenAIEnricher
        enricher = OpenAIEnricher()

    def _notify(doc_name: str, step: str, pct: float):
        """Logue l'étape en cours et notifie l'UI via le callback."""
        logger.info(f"[{doc_name}] {step} ({pct:.0%})")
        if progress_callback:
            progress_callback(doc_name, step, pct)

    results = {}

    for doc in documents:
        name = doc.filename
        logger.info(f"{'=' * 60}")
        logger.info(f"Traitement : {name}  |  catégorie={doc.category}")
        logger.info(
            f"  vision={_vision_active}  "
            f"hiérarchique={_hierarchical_active}  "
            f"enrichissement={enrichment_enabled}"
        )
        logger.info(f"{'=' * 60}")

        try:
            # Étape 1 — Parsing PDF
            _notify(name, "Parsing PDF", 0.0)
            pages = extract_pages(doc.filepath)

            # Étape 2 — Analyse visuelle (optionnelle)
            _notify(name, "Analyse visuelle des images", 0.10)
            if _vision_active:
                pages = describe_images_in_pages(pages)
            else:
                logger.info("  [Vision] désactivée pour ce run")

            # Étape 3 — OCR
            _notify(name, "OCR", 0.22)
            pages = run_ocr_on_pages(pages)

            # Étape 4 — Nettoyage et anonymisation PII (si activée)
            _notify(name, "Nettoyage", 0.34)
            _pii_doc_cfg = cfg.get("pii", {}).get("document_anonymization", {})
            _pii_doc_enabled = _pii_doc_cfg.get("enabled", False)
            _pii_doc_types = set(_pii_doc_cfg["types"]) if _pii_doc_cfg.get("types") else None
            pages = clean_pages(pages, anonymize_pii=_pii_doc_enabled, pii_types=_pii_doc_types)

            # Étape 5 — Chunking sémantique (produit section_path et section_chunk_index)
            _notify(name, "Chunking sémantique", 0.46)
            chunks = chunk_document(pages, doc)

            # Étape 6 — Export Markdown (audit de la qualité de parsing)
            _notify(name, "Export Markdown", 0.58)
            md_path = export_markdown(chunks, doc)
            _notify(name, f"Markdown prêt → {md_path.name}", 0.63)

            # Étape 7 — Enrichissement LLM (optionnel)
            if enricher:
                _notify(name, "Enrichissement LLM", 0.70)
                chunks = enricher.enrich(chunks)

            # Étape 8 — Indexation des chunks dans ChromaDB
            _notify(name, "Indexation ChromaDB (chunks)", 0.78)
            indexed = store.write(chunks, doc)

            # Étape 9 — Indexation des sections (mode hiérarchique)
            n_sections = 0
            if _hierarchical_active and section_store is not None:
                _notify(name, "Indexation sections hiérarchiques", 0.88)
                sections = build_sections(chunks, doc)
                n_sections = section_store.write(sections)
                logger.info(f"  Index sections : {n_sections} sections pour '{name}'")

            _notify(name, "Terminé", 1.0)
            results[name] = {
                "status": "success",
                "chunks": indexed,
                "sections": n_sections,
                "md_path": str(md_path),
            }
            logger.info(
                f"Terminé : {name} — {indexed} chunks, {n_sections} sections | markdown → {md_path}"
            )

        except Exception as exc:
            logger.error(f"Erreur pipeline pour '{name}' : {exc}", exc_info=True)
            results[name] = {
                "status": "error",
                "chunks": 0,
                "sections": 0,
                "md_path": None,
                "error": str(exc),
            }
            if progress_callback:
                progress_callback(name, f"Erreur : {exc}", 0.0)

    return results
