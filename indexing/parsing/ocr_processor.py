import pytesseract
from PIL import Image
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)

_tesseract_configured = False


def _configure_tesseract():
    global _tesseract_configured
    if _tesseract_configured:
        return
    cfg = get_config()
    path = cfg.get("ocr", {}).get("tesseract_cmd", "")
    if path:
        pytesseract.pytesseract.tesseract_cmd = path
    _tesseract_configured = True


def _ocr_image(image: Image.Image, lang: str) -> tuple[str, float]:
    """Run OCR on a single image. Returns (text, confidence).

    Confidence is the average word-level confidence from Tesseract [0, 1].
    Falls back to (empty_string, 0.0) on error.
    """
    try:
        # image_to_data returns per-word confidence (0-100)
        data = pytesseract.image_to_data(
            image, lang=lang, config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )
        confs = [int(c) for c in data["conf"] if str(c).lstrip("-").isdigit() and int(c) >= 0]
        avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0

        text = pytesseract.image_to_string(image, lang=lang, config="--psm 6").strip()
        return text, avg_conf
    except Exception as e:
        logger.warning(f"OCR failed on image: {e}")
        return "", 0.0


def run_ocr_on_pages(pages: list) -> list:
    """Run Tesseract OCR on all page images.

    For each page, appends OCR text to native_text and stores:
    - ocr_char_count : total chars added via OCR
    - ocr_confidence : average Tesseract confidence across all OCR blocks [0, 1]
    """
    _configure_tesseract()
    cfg = get_config()
    lang = cfg.get("ocr", {}).get("languages", "fra+eng")

    for page in pages:
        ocr_texts: list[str] = []
        confidences: list[float] = []

        for img in page.images:
            text, conf = _ocr_image(img, lang)
            if text:
                ocr_texts.append(text)
                confidences.append(conf)

        if ocr_texts:
            ocr_block = "\n---\n".join(ocr_texts)
            page.ocr_char_count = len(ocr_block)
            page.ocr_confidence = sum(confidences) / len(confidences)
            page.native_text = page.native_text + "\n\n[OCR]\n" + ocr_block
        else:
            page.ocr_char_count = 0
            page.ocr_confidence = 1.0  # no OCR = full native confidence

        logger.debug(
            f"  Page {page.page_num}: {len(page.native_text)} chars, "
            f"{len(ocr_texts)} OCR block(s), "
            f"ocr_ratio={page.ocr_ratio:.2f}, conf={page.ocr_confidence:.2f}"
        )

    return pages
