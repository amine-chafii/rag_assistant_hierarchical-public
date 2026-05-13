import base64
import io

from core.logger import get_logger
from core.config import get_config, get_openai_client

logger = get_logger(__name__)

_PROMPT = (
    "Tu analyses une image extraite d'un document PDF technique ou commercial SFR.\n\n"
    "Règles strictes :\n"
    "1. Si l'image contient un TABLEAU de données : reproduis-le intégralement en Markdown "
    "(toutes les colonnes, toutes les lignes, toutes les valeurs visibles).\n"
    "2. Si l'image est un SCHÉMA, FIGURE ou DIAGRAMME : décris-le en détail — éléments représentés, "
    "connexions, flux, légendes, valeurs numériques, protocoles ou équipements mentionnés.\n"
    "3. Si l'image est un logo, une signature, un fond décoratif ou ne contient aucune information "
    "exploitable (texte ou structure) : réponds uniquement le mot SKIP.\n\n"
    "Ne t'introduis pas. Commence directement par le contenu."
)


def describe_images_in_pages(pages: list) -> list:
    """Analyze embedded images in PDF pages using GPT-4o Vision.

    For each page with native text (non-scanned), calls GPT-4o Vision on each embedded
    image. Descriptions are appended to page.native_text so they flow naturally into the
    cleaning, chunking, and indexing steps — no information is lost.

    Scanned pages (native_text < 50 chars) are skipped: OCR handles their full-page image.
    Tiny images below min_image_width / min_image_height are skipped (icons, logos).
    Images the model marks as decorative ('SKIP') are discarded silently.
    """
    cfg = get_config()
    vision_cfg = cfg.get("vision", {})

    if not vision_cfg.get("enabled", True):
        logger.info("Vision analysis disabled (vision.enabled=false) — skipping")
        return pages

    min_w = vision_cfg.get("min_image_width", 100)
    min_h = vision_cfg.get("min_image_height", 100)
    max_tokens = vision_cfg.get("max_tokens_per_image", 800)
    jpeg_quality = vision_cfg.get("jpeg_quality", 85)
    skip_scanned = vision_cfg.get("skip_on_scanned_page", True)

    client = get_openai_client()
    model = cfg["openai"]["llm_model"]

    total_analyzed = 0
    total_described = 0

    for page in pages:
        if not page.images:
            continue

        # Scanned pages are handled by OCR — avoid redundant vision call
        if skip_scanned and len(page.native_text.strip()) < 50:
            logger.debug(f"  Page {page.page_num}: scanned page — vision skipped (OCR will handle)")
            continue

        descriptions = []
        for idx, img in enumerate(page.images, start=1):
            if img.width < min_w or img.height < min_h:
                logger.debug(
                    f"  Page {page.page_num} img {idx}: "
                    f"too small ({img.width}×{img.height}px) — skipped"
                )
                continue

            total_analyzed += 1

            try:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=jpeg_quality)
                b64 = base64.b64encode(buf.getvalue()).decode()

                resp = client.chat.completions.create(
                    model=model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": _PROMPT},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }],
                    max_tokens=max_tokens,
                    temperature=0.1,
                )

                result = resp.choices[0].message.content.strip()

                if _is_skip(result):
                    logger.debug(f"  Page {page.page_num} img {idx}: decorative — skipped by model")
                    continue

                label = "[Tableau vision]" if _is_table(result) else "[Figure vision]"
                descriptions.append(f"{label}\n{result}")
                total_described += 1
                logger.debug(
                    f"  Page {page.page_num} img {idx}: described "
                    f"({len(result)} chars, label={label})"
                )

            except Exception as exc:
                logger.warning(f"  Page {page.page_num} img {idx}: vision API error — {exc}")

        if descriptions:
            page.native_text = page.native_text.rstrip() + "\n\n" + "\n\n".join(descriptions)
            logger.info(
                f"  Page {page.page_num}: {len(descriptions)} image description(s) appended to text"
            )

    logger.info(f"Vision step complete — {total_described}/{total_analyzed} images described")
    return pages


def _is_skip(text: str) -> bool:
    first_line = text.splitlines()[0].strip().upper() if text else ""
    return first_line == "SKIP"


def _is_table(text: str) -> bool:
    """Heuristic: Markdown table has at least 3 lines containing '|'."""
    pipe_lines = sum(1 for line in text.splitlines() if "|" in line)
    return pipe_lines >= 3
