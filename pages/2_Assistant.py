import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from agent.orchestrator import DocumentAssistant

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.source-card {
    background: #f0f4ff;
    border-left: 4px solid #2563eb;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 4px;
    font-size: 0.85em;
}
.source-card-ocr {
    background: #fff8e1;
    border-left: 4px solid #f59e0b;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 4px;
    font-size: 0.85em;
}
.warning-box {
    background: #fff8e1;
    border-left: 4px solid #f59e0b;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 4px;
    font-size: 0.85em;
}
.coverage-complete { color: #16a34a; font-weight: bold; }
.coverage-partial  { color: #ea580c; font-weight: bold; }
.coverage-absent   { color: #dc2626; font-weight: bold; }
.clarification-box {
    background: #eff6ff;
    border-left: 4px solid #1d4ed8;
    padding: 10px 14px;
    margin: 6px 0;
    border-radius: 4px;
}
.subq-box {
    background: #f0fdf4;
    border-left: 4px solid #16a34a;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 4px;
    font-size: 0.85em;
}
.latency-tag { color: #9ca3af; font-size: 0.75em; font-style: italic; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialisation de l'assistant (index BM25 + ChromaDB)…")
def _load_assistant() -> DocumentAssistant:
    return DocumentAssistant()


def _init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_clarification" not in st.session_state:
        st.session_state.pending_clarification = None
    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = False


_init_session()
assistant = _load_assistant()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💬 Assistant IA")

    doc_count = assistant.collection_count()
    sources = assistant.list_sources()
    if doc_count > 0:
        st.markdown(f"**Base documentaire** : {doc_count} chunks")
        if sources:
            with st.expander(f"📂 {len(sources)} document(s) indexé(s)", expanded=False):
                for s in sources:
                    st.markdown(f"• `{s}`")
    else:
        st.warning("Aucun document indexé. Allez sur la page **Indexation** pour charger des PDF.")

    st.divider()

    n_turns = assistant.memory_turn_count()
    if n_turns > 0:
        st.markdown(f"💬 **Contexte mémoire** : {n_turns} échange(s)")

    if st.button("🔄 Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_clarification = None
        assistant.reset_memory()
        st.rerun()

    st.divider()

    st.session_state.debug_mode = st.toggle(
        "🔍 Mode audit / debug",
        value=st.session_state.debug_mode,
        help="Affiche les détails internes (analyse, plan, décomposition, timings, cache).",
    )

    st.divider()
    st.markdown("**ℹ️ Fiabilité**")
    st.markdown(
        "Les réponses sont issues **exclusivement** des documents indexés. "
        "L'assistant cite ses sources (chunk_id) et indique clairement les limites de sa couverture."
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💬 Assistant IA")
st.caption("Posez vos questions sur les documents indexés.")

# ── Helper renderers ──────────────────────────────────────────────────────────

def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📄 Sources utilisées ({len(sources)})", expanded=False):
        for s in sources:
            ocr_ratio = s.get("ocr_ratio", 0.0)
            is_ocr_heavy = ocr_ratio > 0.6
            css_class = "source-card-ocr" if is_ocr_heavy else "source-card"
            ocr_badge = f' · <span style="color:#b45309">OCR {int(ocr_ratio*100)}%</span>' if is_ocr_heavy else ""
            st.markdown(
                f'<div class="{css_class}">'
                f'<b>{s["document"]}</b>'
                f'<br><span style="color:#555">Catégorie : {s["category"]} · '
                f'Page {s["page"]} · Section : {s["section"]}{ocr_badge}</span>'
                f'<br><span style="color:#9ca3af">Score hybride : {s["score"]} · '
                f'chunk_id : <code>{s.get("chunk_id", "?")}</code></span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_sub_questions(sub_questions: list[str]) -> None:
    if not sub_questions:
        return
    with st.expander(f"🔀 Décomposition ({len(sub_questions)} sous-questions)", expanded=False):
        for i, sq in enumerate(sub_questions, 1):
            st.markdown(
                f'<div class="subq-box">🔹 <b>Sous-question {i}</b> : {sq}</div>',
                unsafe_allow_html=True,
            )


def _render_warnings(warnings: list[str]) -> None:
    for w in warnings:
        if w:
            st.markdown(f'<div class="warning-box">⚠️ {w}</div>', unsafe_allow_html=True)


def _coverage_label(coverage: str | None) -> str:
    if coverage == "complete":
        return '<span class="coverage-complete">✅ Couverture complète</span>'
    if coverage == "partial":
        return '<span class="coverage-partial">🔶 Couverture partielle</span>'
    if coverage == "absent":
        return '<span class="coverage-absent">❌ Information absente</span>'
    if coverage == "error":
        return '<span class="coverage-absent">⚠️ Erreur de validation</span>'
    return ""


def _render_debug(result: dict) -> None:
    if not st.session_state.get("debug_mode"):
        return
    with st.expander("🔍 Audit interne", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Analyse**")
            analysis = result.get("analysis", {})
            st.json({
                "type": analysis.get("question_type"),
                "termes": analysis.get("key_terms"),
                "ambiguïté": analysis.get("is_ambiguous"),
                "confiance": analysis.get("confidence"),
            })
        with col2:
            st.markdown("**Plan de recherche**")
            plan = result.get("plan") or {}
            st.json({
                "requêtes": plan.get("search_queries"),
                "top_k": plan.get("top_k"),
                "type": plan.get("question_type"),
            })

        sub_qs = result.get("sub_questions", [])
        if sub_qs:
            st.markdown("**Sous-questions (décomposition)**")
            for i, sq in enumerate(sub_qs, 1):
                st.markdown(f"{i}. {sq}")

        st.markdown("**Timings**")
        latency = result.get("latency_ms", {})
        if latency:
            cols = st.columns(len(latency))
            for col, (k, v) in zip(cols, latency.items()):
                col.metric(k.replace("_ms", ""), f"{v} ms")

        token_usage = result.get("token_usage")
        if token_usage:
            st.markdown("**Tokens OpenAI**")
            st.json(token_usage)

        cache = result.get("embed_cache", "")
        if cache:
            st.markdown(f"**Cache embeddings** : `{cache}`")


# ── Historique ────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            meta = msg["meta"]
            if meta.get("type") == "clarification":
                st.markdown(
                    f'<div class="clarification-box">🤔 {meta["question"]}</div>',
                    unsafe_allow_html=True,
                )
            elif meta.get("type") == "error":
                st.error(msg["content"])
            else:
                badge = _coverage_label(meta.get("coverage"))
                if badge:
                    st.markdown(badge, unsafe_allow_html=True)
                _render_sub_questions(meta.get("sub_questions", []))
                _render_sources(meta.get("sources", []))
                _render_warnings(meta.get("warnings", []))
                if meta.get("latency_ms"):
                    total = meta["latency_ms"].get("total_ms", "?")
                    st.markdown(f'<span class="latency-tag">⏱ {total} ms</span>', unsafe_allow_html=True)

# ── Vérification base non vide ────────────────────────────────────────────────
if doc_count == 0:
    st.warning("⚠️ La base documentaire est vide. Indexez d'abord des documents via la page **Indexation**.")
    st.stop()

# ── Chat input ────────────────────────────────────────────────────────────────
placeholder = (
    "Répondez à la question de clarification ci-dessus…"
    if st.session_state.pending_clarification
    else "Posez votre question sur les documents indexés…"
)

if user_input := st.chat_input(placeholder, key="main_chat_input"):

    # ── Détection clarification ─────────────────────
    is_clarification_response = False

    if st.session_state.pending_clarification:
        original = st.session_state.pending_clarification["original_question"]
        effective_question = f"{original} (Précision apportée : {user_input})"
        st.session_state.pending_clarification = None
        is_clarification_response = True

        display_user_text = f"🔎 Précision : {user_input}"

    else:
        effective_question = user_input
        display_user_text = user_input

    # ── Affichage + stockage user (UNE seule fois) ──
    with st.chat_message("user"):
        st.markdown(display_user_text)

    st.session_state.messages.append({
        "role": "user",
        "content": display_user_text
    })

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents…"):
            result = assistant.answer(effective_question, is_clarification_response=is_clarification_response)

        if result["type"] == "error":
            st.error(result["answer"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "meta": {"type": "error"},
            })

        elif result["type"] == "clarification":
            clarification_q = result["question"]
            response_text = "Pour vous apporter une réponse précise, j'ai besoin d'une précision :"
            st.markdown(response_text)
            st.markdown(
                f'<div class="clarification-box">🤔 {clarification_q}</div>',
                unsafe_allow_html=True,
            )
            st.session_state.pending_clarification = {
                "original_question": effective_question,
                "clarification_question": clarification_q,
            }
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "meta": {
                    "type": "clarification",
                    "question": clarification_q,
                    "latency_ms": result.get("latency_ms", {}),
                },
            })

        else:
            st.markdown(result["answer"])
            badge = _coverage_label(result.get("coverage"))
            if badge:
                st.markdown(badge, unsafe_allow_html=True)
            _render_sub_questions(result.get("sub_questions", []))
            _render_sources(result.get("sources", []))
            _render_warnings(result.get("warnings", []))

            total_ms = result.get("latency_ms", {}).get("total_ms")
            if total_ms:
                st.markdown(f'<span class="latency-tag">⏱ {total_ms} ms</span>', unsafe_allow_html=True)

            _render_debug(result)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "meta": {
                    "type": "answer",
                    "coverage": result.get("coverage"),
                    "sources": result.get("sources", []),
                    "warnings": result.get("warnings", []),
                    "sub_questions": result.get("sub_questions", []),
                    "latency_ms": result.get("latency_ms", {}),
                    "analysis": result.get("analysis", {}),
                    "plan": result.get("plan"),
                    "token_usage": result.get("token_usage"),
                    "embed_cache": result.get("embed_cache", ""),
                },
            })
            
# ── Bannière clarification en attente ─────────────────────────────────────────
if st.session_state.pending_clarification:
    st.info(
        f"💬 En attente de votre précision : "
        f"**{st.session_state.pending_clarification['clarification_question']}**"
    )