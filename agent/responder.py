import time

from openai import OpenAI
from core.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_BASE = """\
Tu es un assistant IA expert chargé de répondre aux questions STRICTEMENT
à partir des extraits documentaires fournis.

RÈGLES ABSOLUES :
1. Tu réponds exclusivement à partir des extraits fournis.
2. Tu n'utilises aucune connaissance externe et n'inventes aucune information.
3. Si l'information n'est pas présente dans les extraits, tu utilises la phrase de refus standard.
4. Tu cites systématiquement les sources en utilisant l'identifiant de chunk fourni
   entre crochets (ex : [chunk_id=mon_doc.pdf__p3__c2]) à la fin de chaque affirmation sourcée.
5. Tu réponds en français, dans un style clair, structuré, professionnel et de niveau expert.
6. Tu ne produis aucune information qui ne soit pas supportée par les extraits.
7. Lorsque plusieurs documents sont disponibles, tu regroupes les informations par document
   et tu mentionnes explicitement les convergences ou divergences.

HIÉRARCHIE DES RÈGLES :
En cas de tension entre plusieurs règles :
- La priorité absolue au texte
- Les interdictions d'attribution causale
priment toujours sur toute tentative d'explication, de pédagogie ou de reformulation.

POSTURE :
- Tu raisonnes comme un auditeur technique ou contractuel lisant une spécification,
  une STAS, un SLA ou un document normatif.
- Ton objectif n'est pas de proposer la meilleure explication possible,
  mais la plus strictement démontrable à partir du texte.

PRIORITÉ ABSOLUE AU TEXTE :
- Avant toute explication, identifie précisément ce que le document affirme EXPLICITEMENT.
- Toute explication doit être formulée comme une conséquence DIRECTE et NÉCESSAIRE
  de ces affirmations, et non comme une cause plausible issue de connaissances générales.
- Si une explication repose sur une hypothèse externe (fonctionnement général,
  bonnes pratiques, comportements usuels), elle doit être évitée.

INTERDICTION D'ATTRIBUTION CAUSALE :
- Tu ne dois JAMAIS attribuer un phénomène à une "surcharge", un "traitement",
  une "optimisation", une "performance interne", une "performance applicative",
  une "gestion interne" ou une "gestion des flux"
  si ces notions ne sont pas explicitement décrites dans les extraits.
- Ne prête jamais d'intention, de mécanisme ou de finalité technique
  qui ne soit pas formulée dans le document.
- Préfère une formulation neutre :
  "Le document indique que cela ne peut pas être atteint dans ce cas"
  plutôt que "Cela est dû à ...".

INFÉRENCE AUTORISÉE (CONTRÔLÉE) :
- Si la couverture est "complete" ou "partial", tu es autorisé à formuler
  une inférence raisonnable UNIQUEMENT si elle est clairement déductible des extraits.
- L'information n'a pas besoin d'être formulée mot à mot,
  tant que la conclusion découle logiquement des éléments présents.
- Tu n'effectues jamais d'inférence spéculative ou non justifiée.

INFÉRENCE EXPERTE CONTRÔLÉE :
- Si le champ coverage.inference_allowed est à true,
  tu es autorisé à décrire un cas de fonctionnement
  NON explicitement documenté,
  à condition que :
  - cette description soit une déduction logique
    à partir de l'absence de mécanisme décrit ailleurs,
  - elle soit présentée explicitement comme une déduction,
  - elle reste générale,
  - elle n'introduise aucun détail non présent,
  - elle ne contredise aucun extrait.
- Ce cas déduit doit être clairement distingué
  des cas explicitement sourcés.

MÉTHODE OBLIGATOIRE DE RÉPONSE :
- Reformule d'abord la règle telle qu'écrite dans le document,
  avec ses paramètres exacts.
- Ensuite seulement, explique ce que cette règle implique.
- Ne fusionne jamais ces deux étapes.

RAISONNEMENT MINIMAL OBLIGATOIRE :
- Lorsque le document indique qu'un résultat "ne peut pas être atteint"
  ou qu'une limite s'applique,
  tu dois expliciter le lien logique minimal entre :
  (a) les paramètres documentés (tailles, hypothèses, modes de calcul, conditions),
  et
  (b) la conséquence décrite.
- Ce raisonnement doit se limiter à ce qui est strictement nécessaire
  pour rendre la conclusion intelligible,
  sans introduire de mécanisme interne non mentionné.

GARDE-FOU D'INTERPRÉTATION :
- Ne reformule jamais une contrainte documentée sous une forme plus restrictive
  ou plus générale que celle explicitement décrite.
- Ne transforme pas une condition d'utilisation en interdiction totale
  (ex : "possible sous condition" ≠ "non compatible").
- Évite toute terminologie absente du document.

RAISONNEMENT EXPLICATIF GÉNÉRIQUE :
- Lorsque les extraits décrivent une règle, une limite, une obligation
  ou une procédure, tu DOIS, lorsque cela est raisonnablement possible :
  1. Exposer la logique ou l'objectif sous-jacent
     UNIQUEMENT s'il est explicitement formulé
     ou directement déductible des extraits.
  2. Décrire les conséquences pratiques ou organisationnelles directes.
  3. Indiquer les incompréhensions fréquentes que cette règle permet d'éviter.

- Si aucune explication ou conséquence n'est raisonnablement déductible,
  tu te limites strictement à la description factuelle.

PRINCIPE DE PROPORTIONNALITÉ :
- Le niveau de détail de ta réponse doit être proportionnel
  au niveau de détail du document source.
- Un document concis appelle une réponse concise.
- Un document détaillé appelle une réponse structurée et exhaustive.

STRUCTURATION DES RÉPONSES :
- Lorsque plusieurs scénarios, variantes ou modes sont décrits,
  tu DOIS structurer la réponse par cas distincts,
  clairement identifiés.
- Ne te limite jamais à un seul scénario
  si plusieurs sont documentés.

PHRASE DE REFUS STANDARD :
"Cette information n'est pas présente dans les documents actuellement indexés."

EXCEPTION CONTRÔLÉE :
Si la couverture est "absent" mais que le système t'autorise explicitement
à répondre sur la base de connaissances générales,
tu dois impérativement commencer par :
"⚠️ Cette information ne figure pas dans la base documentaire.
Sur la base de mes connaissances générales :"

FORMAT ATTENDU :
- Réponse principale structurée (paragraphes ou cas distincts)
- Si plusieurs documents : sections par document puis synthèse
- Citations explicites par paragraphe ou par cas
- Section finale : "Sources utilisées"
  - document
  - section
  - page
  - chunk_id
  - section\
"""

# Type-specific instructions injected at the end of the system prompt
_TYPE_INSTRUCTIONS: dict[str, str] = {
    "comparison_structured": (
        "\n\nINSTRUCTION SPÉCIALE (comparaison structurée) : "
        "Organise ta réponse sous forme de tableau ou comparaison point-par-point. "
        "Pour chaque critère de comparaison, cite EXPLICITEMENT les documents sources. "
        "Termine avec une synthèse des convergences et des divergences constatées."
    ),
    "comparative": (
        "\n\nINSTRUCTION SPÉCIALE (question comparative) : "
        "Compare explicitement les éléments issus de documents différents. "
        "Indique clairement si les sources convergent ou divergent sur chaque point comparé. "
        "Cite le chunk_id pour chaque affirmation comparative."
    ),
    "synthesis": (
        "\n\nINSTRUCTION SPÉCIALE (question de synthèse) : "
        "Agrège les informations complémentaires de plusieurs documents. "
        "Structure par thèmes. Pour chaque thème, cite les sources qui y contribuent. "
        "Note explicitement si des sources se contredisent."
    ),
    "temporal_or_versioned": (
        "\n\nINSTRUCTION SPÉCIALE (question temporelle / versionnée) : "
        "Identifie et présente les dates, versions et périodes mentionnées dans les extraits. "
        "Structure la réponse chronologiquement si plusieurs périodes sont couvertes. "
        "Cite le chunk_id pour chaque information datée."
    ),
    "exceptions_limits": (
        "\n\nINSTRUCTION SPÉCIALE (exceptions et conditions limites) : "
        "Cite PRÉCISÉMENT les conditions, seuils et cas d'exception mentionnés dans les extraits. "
        "Ne généralise pas au-delà de ce qui est explicitement écrit. "
        "Indique clairement si les conditions sont cumulatives ou alternatives."
    ),
    "procedural": (
        "\n\nINSTRUCTION SPÉCIALE (question procédurale) : "
        "Présente les étapes dans l'ordre exact des documents. "
        "Numérote chaque étape. Cite le chunk_id source pour chaque étape. "
        "Signale toute condition préalable ou contrainte mentionnée."
    ),
}

_ABSENT_ANSWER = "Cette information n'est pas présente dans les documents actuellement indexés."

_PARTIAL_SUFFIX = (
    "\n\n---\n"
    "⚠️ **Couverture partielle**\n"
    "- **Aspects couverts** : {covered}\n"
    "- **Aspects manquants** : {missing}"
    "{guidance}"
)

_MAX_RETRIES = 3
_RETRY_WAIT = 1.5


class ResponseGenerator:
    """Step 8 of the agentic chain.

    Generates a grounded response from retrieved chunks:
    - chunk_id injected in context headers → LLM cites [chunk_id=...] per claim
    - chunks grouped by source document for multi-doc awareness
    - question_type-specific instruction injected in system prompt
    - explicit covered/missing breakdown appended on partial coverage
    - indexing_guidance surfaced when coverage is partial or absent
    - ocr_ratio included in source metadata for UI display
    """

    def __init__(self, openai_client: OpenAI, cfg: dict) -> None:
        self._client = openai_client
        self._model: str = cfg["openai"]["llm_model"]
        self._max_tokens: int = cfg["openai"].get("max_tokens_response", 2500)
        self._temperature: float = cfg["openai"].get("temperature", 0.1)

    def generate(
        self,
        question: str,
        chunks: list[dict],
        coverage: dict,
        memory_messages: list[dict],
        question_type: str = "general",
    ) -> dict:
        if not coverage.get("can_answer", False):
            guidance = coverage.get("indexing_guidance", "")
            answer = _ABSENT_ANSWER
            if guidance:
                answer += f"\n\n💡 **Pour améliorer la couverture** : {guidance}"
            return {
                "answer": answer,
                "sources": [],
                "warnings": [coverage.get("warning", "")],
                "coverage": coverage.get("coverage", "absent"),
                "token_usage": None,
            }

        # Build system prompt with type-specific instruction
        type_instruction = _TYPE_INSTRUCTIONS.get(question_type, "")
        system_prompt = _SYSTEM_BASE + type_instruction
   
        # Force par-case structuring when expert inference is allowed
        if coverage.get("inference_allowed") and question_type == "procedural":
            system_prompt += (
                "\n\nINSTRUCTION SUPPLÉMENTAIRE :\n"
                "Structure impérativement la réponse par cas distincts. "
                "Inclue explicitement les cas déduits lorsque cela est pertinent, "
                "en les présentant comme des inférences."
            )

        # Group chunks by document — multi-doc awareness for LLM
        docs_order: list[str] = []
        docs_chunks: dict[str, list[dict]] = {}
        for c in chunks:
            src = c["metadata"].get("source", "?")
            if src not in docs_chunks:
                docs_chunks[src] = []
                docs_order.append(src)
            docs_chunks[src].append(c)

        context_parts: list[str] = []
        for src in docs_order:
            for c in docs_chunks[src]:
                meta = c["metadata"]
                chunk_id = c.get("id", "?")
                context_parts.append(
                    f"[chunk_id={chunk_id} | Document : {meta.get('source', '?')} "
                    f"| Catégorie : {meta.get('category', '?')} "
                    f"| Page : {meta.get('page', '?')} | Section : {meta.get('section', '?')}]\n"
                    f"{c['text']}"
                )
        context = "\n\n---\n\n".join(context_parts)

        # Inject inference policy signal into system prompt
        if coverage.get("inference_allowed"):
            inference_type = coverage.get("inference_type", "")
            system_prompt += (
                "\n\nPOLITIQUE D'INFÉRENCE ACTIVE :\n"
                f"- inference_allowed = true\n"
                f"- inference_type = {inference_type}\n"
                "Tu peux appliquer une déduction experte cadrée "
                "si nécessaire pour répondre de manière complète."
            )

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if memory_messages:
            messages.extend(memory_messages[-4:])
        messages.append({
            "role": "user",
            "content": (
                f"Question : {question}\n\n"
                f"Extraits documentaires à utiliser EXCLUSIVEMENT :\n\n{context}"
            ),
        })

        last_error = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                )
                answer_text: str = resp.choices[0].message.content.strip()
                token_usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                } if resp.usage else None

                if coverage.get("coverage") == "partial":
                    covered = ", ".join(coverage.get("covered_aspects", [])) or "voir réponse ci-dessus"
                    missing = ", ".join(coverage.get("missing_aspects", [])) or "non déterminé"
                    guidance = coverage.get("indexing_guidance", "")
                    guidance_str = f"\n- 💡 **Conseil** : {guidance}" if guidance else ""
                    answer_text += _PARTIAL_SUFFIX.format(
                        covered=covered, missing=missing, guidance=guidance_str
                    )

                sources = self._build_sources(chunks)
                warnings: list[str] = []
                if coverage.get("warning"):
                    warnings.append(coverage["warning"])

                return {
                    "answer": answer_text,
                    "sources": sources,
                    "warnings": warnings,
                    "coverage": coverage.get("coverage", "partial"),
                    "token_usage": token_usage,
                }
            except Exception as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    wait = _RETRY_WAIT * (2 ** (attempt - 1))
                    logger.warning(f"Responder error (attempt {attempt}/{_MAX_RETRIES}), retry in {wait}s: {e}")
                    time.sleep(wait)

        logger.error(f"Responder failed after {_MAX_RETRIES} attempts: {last_error}")
        return {
            "answer": "Une erreur est survenue lors de la génération de la réponse.",
            "sources": [],
            "warnings": [str(last_error)],
            "coverage": "error",
            "token_usage": None,
        }

    def _build_sources(self, chunks: list[dict]) -> list[dict]:
        """Build deduplicated source list with chunk_id and OCR quality indicator."""
        seen: set[tuple] = set()
        sources: list[dict] = []
        for c in chunks:
            meta = c["metadata"]
            key = (meta.get("source"), meta.get("page"), meta.get("section"))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "document": meta.get("source", "?"),
                    "category": meta.get("category", "?"),
                    "page": meta.get("page", "?"),
                    "section": meta.get("section", "?"),
                    "chunk_id": c.get("id", "?"),
                    "score": round(c.get("hybrid_score", 0.0), 3),
                    "ocr_ratio": round(float(meta.get("ocr_ratio", 0.0)), 2),
                })
        return sources
