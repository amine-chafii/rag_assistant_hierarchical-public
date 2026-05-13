import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from indexing.ingest.document_loader import load_documents
from indexing.pipeline import run_pipeline
from core.config import get_config

# ── Config ────────────────────────────────────────────────────────────────────
try:
    cfg = get_config()
    CATEGORIES = cfg.get("document", {}).get("categories", ["Général"])
    DEFAULT_CAT = cfg.get("document", {}).get("default_category", "Général")
    _vision_cfg = cfg.get("vision", {}).get("enabled", True)
    _hierarchical_cfg = cfg.get("hierarchical_retrieval", {}).get("enabled", True)
except Exception:
    CATEGORIES = ["Général"]
    DEFAULT_CAT = "Général"
    _vision_cfg = True
    _hierarchical_cfg = True

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Options d'indexation")

    st.markdown("**Traitements optionnels (override runtime)**")

    enrichment_enabled = st.checkbox(
        "Activer enrichissement LLM",
        value=False,
        help=(
            "Reformule chaque chunk court/dense via GPT-4o pour améliorer la recherche. "
            "Augmente le coût et la durée d'indexation."
        ),
    )
    if enrichment_enabled:
        st.caption("⚡ GPT-4o reformulera les chunks détectés comme trop courts, "
                   "contenant des acronymes ou à forte densité conceptuelle.")

    vision_enabled = st.checkbox(
        "Activer analyse visuelle des images (Vision)",
        value=_vision_cfg,
        help=(
            "Utilise GPT-4o Vision pour décrire les figures, schémas et tableaux "
            "embarqués dans les PDF. Désactivez pour réduire le coût sur des PDFs "
            "sans images significatives."
        ),
    )
    if not vision_enabled and _vision_cfg:
        st.caption("Vision désactivée pour ce run (override config).")

    st.divider()

    try:
        st.markdown(f"**Embeddings** : `{cfg['openai']['embedding_model']}`")
        st.markdown(f"**LLM** : `{cfg['openai']['llm_model']}`")
        st.markdown(f"**ChromaDB** : `{cfg['chromadb']['persist_path']}`")
        st.markdown(f"**Collection** : `{cfg['chromadb']['collection_name']}`")
        if _hierarchical_cfg:
            sec_coll = cfg.get("hierarchical_retrieval", {}).get("section_collection", "chroma_sections")
            st.markdown(f"**Sections** : `{sec_coll}`")
        md_dir = cfg.get("export", {}).get("markdown_dir", "./data/markdown")
        st.markdown(f"**Markdown** : `{md_dir}`")
        api_key = cfg["openai"].get("api_key", "")
        if not api_key:
            st.error("⚠️ OPENAI_API_KEY manquante dans le fichier .env")
        else:
            st.success(f"Clé API : `{api_key[:8]}…`")
    except Exception as e:
        st.error(f"Erreur de configuration : {e}")

    if _hierarchical_cfg:
        st.divider()
        st.info(
            "**Recherche hiérarchique activée**\n\n"
            "L'indexation construit un index de sections en plus des chunks. "
            "Désactivez via `hierarchical_retrieval.enabled: false` dans settings.yaml."
        )

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📑 Indexation de documents")
st.caption(
    "Importez vos PDF pour les indexer et les rendre interrogeables via l'assistant IA. "
    "**Hierarchical RAG** — index sections + chunks."
)
st.divider()

# ── Step 1 : Upload ───────────────────────────────────────────────────────────
st.header("1️⃣  Chargement des documents")
uploaded = st.file_uploader(
    "Glissez vos fichiers PDF ici",
    type=["pdf"],
    accept_multiple_files=True,
    help="Formats acceptés : PDF uniquement",
)

if not uploaded:
    st.info("Aucun fichier chargé. Sélectionnez un ou plusieurs PDF pour commencer.")
    st.stop()

# ── Step 2 : Catégories ───────────────────────────────────────────────────────
st.header("2️⃣  Catégorisation des documents")

header_cols = st.columns([4, 2, 1, 1])
header_cols[0].markdown("**Fichier**")
header_cols[1].markdown("**Catégorie**")
header_cols[2].markdown("**Taille**")
header_cols[3].markdown("**Statut**")
st.divider()

category_overrides = {}
for f in uploaded:
    default_idx = CATEGORIES.index(DEFAULT_CAT) if DEFAULT_CAT in CATEGORIES else 0
    c1, c2, c3, c4 = st.columns([4, 2, 1, 1])
    c1.markdown(f"📄 `{f.name}`")
    selected = c2.selectbox(
        "Catégorie",
        CATEGORIES,
        index=default_idx,
        key=f"cat__{f.name}",
        label_visibility="collapsed",
    )
    c3.markdown(f"`{f.size / 1024:.1f} Ko`")
    c4.markdown("✅")
    category_overrides[f.name] = selected

st.divider()

# ── Step 3 : Lancement ───────────────────────────────────────────────────────
st.header("3️⃣  Lancement")

col_info, col_btn = st.columns([3, 1])
with col_info:
    enrichment_label = (
        "**Enrichissement LLM** : activé ⚡" if enrichment_enabled
        else "**Enrichissement LLM** : désactivé"
    )
    vision_label = (
        "**Vision GPT-4o** : activée" if vision_enabled
        else "**Vision GPT-4o** : désactivée (override)"
    )
    hierarchical_label = (
        "**Recherche hiérarchique** : activée (sections + chunks)" if _hierarchical_cfg
        else "**Recherche hiérarchique** : désactivée (chunks seuls)"
    )
    st.markdown(
        f"Documents à traiter : **{len(uploaded)}**  \n"
        f"{enrichment_label}  \n"
        f"{vision_label}  \n"
        f"{hierarchical_label}  \n"
        f"Un fichier Markdown sera généré pour chaque PDF **avant** l'indexation ChromaDB."
    )

with col_btn:
    start = st.button("🚀 Démarrer l'indexation", type="primary", use_container_width=True)

if not start:
    st.stop()

# ── Step 4 : Progression ─────────────────────────────────────────────────────
st.header("4️⃣  Progression")

with st.spinner("Chargement des fichiers en mémoire…"):
    docs = load_documents(uploaded, category_overrides)

progress_widgets: dict = {}
for doc in docs:
    with st.container(border=True):
        st.markdown(f"**{doc.filename}** — `{doc.category}` — `{doc.size_bytes / 1024:.1f} Ko`")
        progress_widgets[doc.filename] = {
            "bar": st.progress(0.0, text="En attente…"),
            "status": st.empty(),
        }


def _progress_callback(doc_name: str, step: str, pct: float):
    if doc_name not in progress_widgets:
        return
    if pct >= 1.0:
        icon = "✅"
    elif pct == 0.0 and "Erreur" in step:
        icon = "❌"
    elif "Markdown prêt" in step:
        icon = "📝"
    elif "section" in step.lower():
        icon = "🗂️"
    else:
        icon = "⏳"
    progress_widgets[doc_name]["bar"].progress(min(pct, 1.0), text=f"{icon} {step}")
    progress_widgets[doc_name]["status"].caption(f"{pct:.0%} complété")


results = run_pipeline(
    documents=docs,
    enrichment_enabled=enrichment_enabled,
    vision_enabled=vision_enabled,
    progress_callback=_progress_callback,
)

# ── Step 5 : Résultats ───────────────────────────────────────────────────────
st.divider()
st.header("5️⃣  Résultats")

success_count = sum(1 for r in results.values() if r["status"] == "success")
error_count = len(results) - success_count
total_chunks = sum(r.get("chunks", 0) for r in results.values())
total_sections = sum(r.get("sections", 0) for r in results.values())

if _hierarchical_cfg:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Documents traités", len(results))
    m2.metric("Succès", success_count)
    m3.metric("Erreurs", error_count)
    m4.metric("Chunks indexés", total_chunks)
    m5.metric("Sections indexées", total_sections)
else:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents traités", len(results))
    m2.metric("Succès", success_count)
    m3.metric("Erreurs", error_count)
    m4.metric("Chunks indexés", total_chunks)

st.divider()
for filename, result in results.items():
    if result["status"] == "success":
        extra = f", {result.get('sections', 0)} sections" if _hierarchical_cfg else ""
        st.success(f"✅ **{filename}** — {result['chunks']} chunks{extra} indexés")
    else:
        st.error(f"❌ **{filename}** — {result.get('error', 'Erreur inconnue')}")

# ── Step 6 : Fichiers Markdown ────────────────────────────────────────────────
md_results = {
    fn: r for fn, r in results.items()
    if r["status"] == "success" and r.get("md_path")
}

if md_results:
    st.divider()
    st.header("6️⃣  Fichiers Markdown générés")
    st.caption(
        "Ces fichiers représentent le contenu extrait et découpé de chaque PDF. "
        "Inspectez-les pour vérifier la qualité du parsing avant usage."
    )

    for filename, result in md_results.items():
        md_path = Path(result["md_path"])
        if not md_path.exists():
            st.warning(f"Fichier introuvable : {md_path}")
            continue

        md_content = md_path.read_text(encoding="utf-8")

        with st.container(border=True):
            col_title, col_dl = st.columns([5, 1])
            col_title.markdown(f"📝 **{md_path.name}** — `{len(md_content):,}` caractères")
            col_dl.download_button(
                label="⬇️ Télécharger",
                data=md_content,
                file_name=md_path.name,
                mime="text/markdown",
                key=f"dl__{filename}",
                use_container_width=True,
            )
            with st.expander("Aperçu du fichier Markdown", expanded=False):
                preview = md_content[:3000]
                if len(md_content) > 3000:
                    preview += f"\n\n…*(tronqué — {len(md_content) - 3000:,} caractères supplémentaires)*"
                st.markdown(preview)

if error_count == 0 and success_count > 0:
    st.balloons()
