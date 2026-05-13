"""
Anonymisation des données personnelles (PII) avant transmission au LLM.

Couverture (détection par regex, sans dépendance ML supplémentaire) :
  - Adresses e-mail
  - Numéros de téléphone français (mobile + fixe, formats variés)
  - Numéros de sécurité sociale français / INSEE (15 chiffres)
  - IBAN (pays européens courants)
  - Numéros SIRET (14 chiffres)
  - Adresses IPv4
  - Numéros de carte bancaire (Visa, Mastercard, Amex, CB/Discover)

Usage :
    from core.pii_anonymizer import anonymize
    result = anonymize("Appelez le 06 12 34 56 78 ou écrivez à jean.martin@example.com")
    print(result.text)         # "Appelez le [TELEPHONE] ou écrivez à [EMAIL]"
    print(result.replacements) # {"telephone": 1, "email": 1}
    print(result.total)        # 2
"""

import re
from dataclasses import dataclass, field

from core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AnonymizationResult:
    text: str
    replacements: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.replacements.values())


# ── Patterns PII (ordre : du plus spécifique au plus général) ─────────────────

_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    # Adresses e-mail
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    # Numéros de téléphone français :
    #   0X XX XX XX XX  /  0X.XX.XX.XX.XX  /  +33 X XX XX XX XX  /  0033...
    (
        "telephone",
        re.compile(
            r"(?<!\d)"
            r"(?:\+33[\s.\-]?|0033[\s.\-]?|0)"
            r"[1-9]"
            r"(?:[\s.\-]?\d{2}){4}"
            r"(?!\d)"
        ),
        "[TELEPHONE]",
    ),
    # Numéro de sécurité sociale français (INSEE) :
    #   [12] YY MM DEP CCC OOO KK  →  15 chiffres avec espaces optionnels
    (
        "ssn_fr",
        re.compile(
            r"\b[12]\s?\d{2}\s?"
            r"(?:0[1-9]|1[0-2]|2[0-9]|9[0-9])\s?"  # mois (inclus codes spéciaux)
            r"\d{2,3}\s?\d{3}\s?\d{3}\s?\d{2}\b"
        ),
        "[NUMERO_SECU]",
    ),
    # IBAN (pays européens + territoires associés)
    (
        "iban",
        re.compile(
            r"\b(?:FR|DE|GB|ES|IT|BE|NL|CH|LU|PT|AT|IE|FI|SE|DK|NO|PL|CZ|HU|RO|"
            r"SK|SI|EE|LT|LV|HR|BG|CY|MT|GR|MC|SM|AD|LI|IS)\d{2}"
            r"(?:[\s\-]?[A-Z0-9]{4}){4,6}"
            r"(?:[\s\-]?[A-Z0-9]{1,4})?\b",
            re.IGNORECASE,
        ),
        "[IBAN]",
    ),
    # Numéro SIRET (14 chiffres : SIREN 9 + NIC 5)
    #   Format : XXX XXX XXX XXXXX  ou  XXXXXXXXXXXXXX
    (
        "siret",
        re.compile(r"\b\d{3}[\s]?\d{3}[\s]?\d{3}[\s]?\d{5}\b"),
        "[SIRET]",
    ),
    # Adresses IPv4
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
        ),
        "[IP_ADDRESS]",
    ),
    # Numéros de carte bancaire (avec espaces ou tirets entre groupes)
    #   Visa (16) / Mastercard (16) / Amex (15) / CB-Discover (16)
    (
        "card",
        re.compile(
            r"\b(?:"
            r"4\d{3}(?:[\s\-]\d{4}){3}"           # Visa
            r"|5[1-5]\d{2}(?:[\s\-]\d{4}){3}"      # Mastercard
            r"|3[47]\d{2}[\s\-]\d{6}[\s\-]\d{5}"   # Amex
            r"|6(?:011|5\d{2})(?:[\s\-]\d{4}){3}"  # Discover / CB
            r")\b"
        ),
        "[CARTE_BANCAIRE]",
    ),
]


def anonymize(
    text: str,
    enabled_types: set[str] | None = None,
) -> AnonymizationResult:
    """
    Remplace les PII détectées par des balises anonymisées.

    Args:
        text: Texte brut à anonymiser.
        enabled_types: Sous-ensemble de types PII à traiter (None = tous).
            Valeurs reconnues : email, telephone, ssn_fr, iban, siret, ipv4, card.

    Returns:
        AnonymizationResult avec le texte anonymisé et le nombre de remplacements par type.
    """
    replacements: dict[str, int] = {}

    for pii_type, pattern, placeholder in _PATTERNS:
        if enabled_types is not None and pii_type not in enabled_types:
            continue

        count = len(pattern.findall(text))
        if count:
            text = pattern.sub(placeholder, text)
            replacements[pii_type] = count
            logger.debug(f"PII anonymisées : {count}× {pii_type}")

    if replacements:
        logger.info(f"Anonymisation PII terminée : {replacements}")

    return AnonymizationResult(text=text, replacements=replacements)
