import re
from rank_bm25 import BM25Okapi
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)

# French stopwords — keeps content tokens, removes grammatical noise
_STOPWORDS_FR: frozenset[str] = frozenset({
    "le", "la", "les", "de", "du", "des", "un", "une", "en", "et", "ou",
    "à", "au", "aux", "ce", "se", "si", "ne", "pas", "par", "sur", "pour",
    "avec", "dans", "est", "sont", "être", "avoir", "que", "qui", "qu",
    "il", "elle", "ils", "elles", "nous", "vous", "je", "tu", "on",
    "mais", "car", "donc", "or", "ni", "lors", "après", "avant", "très",
    "plus", "moins", "bien", "tout", "aussi", "même", "dont", "où",
})

# French and business/legal acronym expansion table
# Key = lowercase acronym, value = space-separated expansion terms
_ACRONYMS: dict[str, str] = {
    "ttc": "toutes taxes comprises",
    "tvac": "toutes taxes comprises",
    "ht": "hors taxes",
    "tva": "taxe valeur ajoutée",
    "rh": "ressources humaines",
    "daf": "directeur administratif financier",
    "dsi": "directeur systèmes information",
    "cdi": "contrat durée indéterminée",
    "cdd": "contrat durée déterminée",
    "ca": "chiffre affaires",
    "cpf": "compte personnel formation",
    "sla": "service level agreement niveau service",
    "kpi": "indicateur performance clé",
    "nda": "accord confidentialité non-disclosure",
    "rgpd": "règlement général protection données",
    "gdpr": "règlement général protection données",
    "api": "interface programmation application",
    "poc": "preuve concept proof concept",
    "moa": "maîtrise ouvrage",
    "moe": "maîtrise oeuvre",
    "bpu": "bordereau prix unitaires",
    "bdc": "bon commande",
    "pv": "procès verbal",
    "cr": "compte rendu",
    "cg": "conditions générales",
    "cgv": "conditions générales vente",
    "cgu": "conditions générales utilisation",
    "sa": "société anonyme",
    "sas": "société actions simplifiée",
    "sarl": "société responsabilité limitée",
}

# Business/legal synonym table (token → list of synonyms)
_SYNONYMS: dict[str, list[str]] = {
    "contrat": ["convention", "accord", "marché"],
    "accord": ["convention", "contrat", "protocole"],
    "employé": ["salarié", "collaborateur", "agent"],
    "salarié": ["employé", "collaborateur", "agent"],
    "rémunération": ["salaire", "traitement", "indemnité"],
    "salaire": ["rémunération", "traitement", "indemnité"],
    "résiliation": ["rupture", "dénonciation", "annulation"],
    "rupture": ["résiliation", "dénonciation"],
    "pénalité": ["sanction", "amende", "pénalisation"],
    "délai": ["échéance", "terme", "durée"],
    "prestation": ["service", "mission", "fourniture"],
    "fournisseur": ["prestataire", "titulaire", "cocontractant"],
    "client": ["acheteur", "donneur"],
    "livraison": ["fourniture", "remise", "livrable"],
    "facture": ["facturation", "honoraires"],
    "prix": ["tarif", "coût", "montant"],
    "garantie": ["assurance", "caution"],
    "obligation": ["engagement", "devoir", "responsabilité"],
    "résilier": ["annuler", "mettre fin", "dénoncer"],
    "modalité": ["condition", "disposition", "clause"],
    "clause": ["disposition", "article", "stipulation"],
    "article": ["clause", "disposition", "alinéa"],
}


def _expand_query(query: str, cfg: dict) -> str:
    """Expand query with acronyms, synonyms, and plural/singular variants.

    Only appends expansion tokens — the original query is preserved intact.
    Expansion is controlled per-feature via bm25_expansion settings.
    """
    bm25_cfg = cfg.get("bm25_expansion", {})
    if not bm25_cfg.get("enabled", True):
        return query

    words = query.lower().split()
    additions: list[str] = []
    seen: set[str] = set(words)

    for word in words:
        # Strip punctuation for lookup
        clean = re.sub(r"[^\w]", "", word)
        if not clean:
            continue

        # Acronym expansion
        if bm25_cfg.get("expand_acronyms", True) and clean in _ACRONYMS:
            for term in _ACRONYMS[clean].split():
                if term not in seen:
                    additions.append(term)
                    seen.add(term)

        # Synonym expansion
        if bm25_cfg.get("expand_synonyms", True) and clean in _SYNONYMS:
            for syn in _SYNONYMS[clean]:
                for term in syn.split():
                    if term not in seen:
                        additions.append(term)
                        seen.add(term)

        # Plural ↔ singular variants (simple French heuristics)
        if bm25_cfg.get("expand_plurals", True) and len(clean) > 3:
            if clean.endswith("s"):
                singular = clean[:-1]
                if singular not in seen:
                    additions.append(singular)
                    seen.add(singular)
            else:
                plural = clean + "s"
                if plural not in seen:
                    additions.append(plural)
                    seen.add(plural)

    if additions:
        return query + " " + " ".join(additions)
    return query


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, remove stopwords and 1-char tokens."""
    tokens = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return [t for t in tokens if t not in _STOPWORDS_FR and len(t) > 1]


class BM25Index:
    """BM25Okapi index with query expansion for improved lexical recall — V2.

    Query expansion adds acronym development, business synonyms, and
    plural/singular variants before tokenization. Expansion is configurable
    per-feature in settings.yaml under bm25_expansion.
    """

    def __init__(self, documents: list[dict]) -> None:
        self._docs = documents
        self._cfg = get_config()
        corpus = [tokenize(d["text"]) for d in documents]
        self._bm25 = BM25Okapi(corpus)
        logger.info(f"BM25 index built — {len(documents)} documents")

    def search(
        self,
        query: str,
        n_results: int = 20,
        source_filter: list[str] | None = None,
    ) -> list[dict]:
        expanded = _expand_query(query, self._cfg)
        tokens = tokenize(expanded)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)

        candidates = []
        for i, score in enumerate(scores):
            doc = self._docs[i]
            if source_filter and doc["metadata"].get("source") not in source_filter:
                continue
            candidates.append((i, float(score)))

        top = sorted(candidates, key=lambda x: x[1], reverse=True)[:n_results]
        return [
            {**self._docs[idx], "bm25_score": score}
            for idx, score in top
            if score > 0.0
        ]
