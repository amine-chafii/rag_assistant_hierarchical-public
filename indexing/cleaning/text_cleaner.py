import re
from core.logger import get_logger
from core.pii_anonymizer import anonymize as _anonymize_pii

logger = get_logger(__name__)

_ARTIFACTS = [
    (r"\f", "\n"),
    (r"[ \t]+\n", "\n"),
    (r"\n{3,}", "\n\n"),
    (r"[ \t]{2,}", " "),
    (r"(\w)-\n(\w)", r"\1\2"),
    (r"\[OCR\]\s*\n---\s*\n", "\n"),
]

# Built-in footer patterns (language-neutral)
_BUILTIN_FOOTER_RE = re.compile(
    r"(page\s+\d+\s*(sur|of|/)\s*\d+|confidentiel|©\s*\d{4})",
    re.IGNORECASE,
)

_footer_re: re.Pattern | None = None


def _get_footer_re() -> re.Pattern:
    global _footer_re
    if _footer_re is not None:
        return _footer_re

    try:
        from core.config import get_config
        extra = get_config().get("cleaning", {}).get("footer_patterns", [])
    except Exception:
        extra = []

    if not extra:
        _footer_re = _BUILTIN_FOOTER_RE
    else:
        combined = _BUILTIN_FOOTER_RE.pattern + "|" + "|".join(f"({p})" for p in extra)
        _footer_re = re.compile(combined, re.IGNORECASE)

    return _footer_re


def clean_text(
    text: str,
    anonymize_pii: bool = False,
    pii_types: set[str] | None = None,
) -> str:
    for pattern, replacement in _ARTIFACTS:
        text = re.sub(pattern, replacement, text)
    footer_re = _get_footer_re()
    lines = [ln for ln in text.splitlines() if not footer_re.search(ln)]
    text = "\n".join(lines).strip()

    if anonymize_pii:
        result = _anonymize_pii(text, enabled_types=pii_types)
        if result.total > 0:
            text = result.text

    return text


def clean_pages(
    pages: list,
    anonymize_pii: bool = False,
    pii_types: set[str] | None = None,
) -> list:
    for page in pages:
        before = len(page.native_text)
        page.native_text = clean_text(page.native_text, anonymize_pii=anonymize_pii, pii_types=pii_types)
        logger.debug(f"  Page {page.page_num}: {before} -> {len(page.native_text)} chars after cleaning")
    return pages
