from dataclasses import dataclass, field
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
import io
from core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PageContent:
    page_num: int
    native_text: str
    images: list = field(default_factory=list)
    # OCR quality metadata (populated by ocr_processor)
    native_char_count: int = 0   # chars from native extraction before OCR
    ocr_char_count: int = 0      # chars added by OCR
    ocr_confidence: float = 1.0  # average Tesseract confidence [0,1]; 1.0 if no OCR

    @property
    def ocr_ratio(self) -> float:
        """Fraction of text that comes from OCR. 0 = fully native, 1 = fully OCR."""
        total = self.native_char_count + self.ocr_char_count
        return self.ocr_char_count / total if total > 0 else 0.0


def extract_pages(filepath: str) -> list:
    path = Path(filepath)
    logger.info(f"Parsing PDF: {path.name}")
    pages = []

    doc = fitz.open(str(path))
    for page_num in range(len(doc)):
        page = doc[page_num]
        native_text = page.get_text("text")

        images = []
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                base_img = doc.extract_image(xref)
                img = Image.open(io.BytesIO(base_img["image"])).convert("RGB")
                images.append(img)
            except Exception as e:
                logger.warning(f"  Page {page_num + 1}: image extraction failed — {e}")

        # Render full page when native text is sparse (scanned page)
        if len(native_text.strip()) < 50:
            pix = page.get_pixmap(dpi=300)
            full_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.insert(0, full_img)

        page_obj = PageContent(
            page_num=page_num + 1,
            native_text=native_text,
            images=images,
            native_char_count=len(native_text),
        )
        pages.append(page_obj)

    doc.close()
    logger.info(f"  Extracted {len(pages)} pages from {path.name}")
    return pages
