# RAG Assistant Hierarchical

Assistant IA conversationnel basé sur vos propres documents PDF, avec une architecture RAG (*Retrieval-Augmented Generation*) hiérarchique à deux niveaux : sections → chunks.

## Fonctionnalités principales

- **Indexation hiérarchique** : chaque document est découpé en sections puis en chunks, créant deux index ChromaDB complémentaires pour une récupération plus précise.
- **Recherche hybride** : fusion des scores vectoriels (similarité sémantique) et BM25 (correspondance lexicale), avec expansion de requête automatique (acronymes, synonymes, pluriels).
- **Chaîne agentic en 9 étapes** : validation, analyse, détection d'ambiguïté, décomposition, planification, recherche, validation de couverture, génération ancrée, mémoire conversationnelle.
- **Analyse visuelle (Vision)** : les figures, schémas et tableaux embarqués dans les PDF sont décrits par GPT-4o Vision et réinjectés dans le texte indexé.
- **OCR intégré** : Tesseract traite automatiquement les pages scannées, avec suivi du taux OCR par chunk.
- **Protection des données (PII)** : détection et anonymisation par regex de 7 types d'identifiants personnels (email, téléphone, IBAN, SIRET, numéro de sécurité sociale, carte bancaire, IPv4).
- **Interface Streamlit** : application web multi-pages avec mode debug, indicateurs de couverture, visualisation des sources et téléchargement des Markdown.

---

## Architecture

```
Utilisateur
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Interface Streamlit                                │
│  ┌─────────────────┐   ┌─────────────────────────┐  │
│  │  1_Indexation   │   │    2_Assistant           │  │
│  └────────┬────────┘   └──────────┬──────────────┘  │
└───────────┼───────────────────────┼─────────────────┘
            │                       │
            ▼                       ▼
┌────────────────────┐  ┌───────────────────────────┐
│  Pipeline (9 étapes)│  │  Orchestrateur Agentic    │
│                    │  │  (9 étapes de décision)   │
│  PDF → Pages       │  │                           │
│  → Vision (opt.)   │  │  Analyse → Décomposition  │
│  → OCR             │  │  → Plan → Recherche       │
│  → Nettoyage PII   │  │  → Validation → Réponse   │
│  → Chunks          │  │  → Mémoire                │
│  → Markdown        │  └──────────────┬────────────┘
│  → Enrichissement  │                 │
│  → ChromaDB chunks │  ┌──────────────▼────────────┐
│  → ChromaDB sections│  │  HierarchicalSearcher     │
└────────────────────┘  │                           │
                         │  Étape 1 : Sections       │
         ChromaDB        │  Étape 2 : Chunks + boost │
    ┌────────────────┐   │  Étape 3 : Diversité      │
    │  documents     │◄──│  Étape 4 : Boost struct.  │
    │  (chunks)      │   └───────────────────────────┘
    ├────────────────┤
    │  chroma_sections│
    │  (sections)    │
    └────────────────┘
```

### Pipeline d'indexation (9 étapes)

| Étape | Nom | Description |
|-------|-----|-------------|
| 1 | Parsing PDF | Extraction du texte et des images via PyMuPDF |
| 2 | Vision | Description des figures/tableaux par GPT-4o Vision *(optionnel)* |
| 3 | OCR | Reconnaissance de caractères Tesseract sur les pages scannées |
| 4 | Nettoyage | Suppression des artefacts, anonymisation PII *(optionnel)* |
| 5 | Chunking | Découpage en chunks de 800 tokens avec chevauchement, détection de sections |
| 6 | Export Markdown | Sauvegarde structurée pour audit de qualité |
| 7 | Enrichissement | Reformulation LLM des chunks courts ou denses *(optionnel)* |
| 8 | Index chunks | Écriture des vecteurs dans ChromaDB (`documents`) |
| 9 | Index sections | Écriture de l'index hiérarchique dans ChromaDB (`chroma_sections`) |

### Pipeline de récupération (4 étapes)

| Étape | Nom | Description |
|-------|-----|-------------|
| 1 | Recherche sections | Hybride vector+BM25 sur l'index de sections (top 5) |
| 2 | Recherche chunks | Hybride sur les chunks avec boost additionnel pour les sections candidates |
| 3 | Diversité | Round-robin pour garantir ≥2 sections distinctes dans les résultats |
| 4 | Boost structurel | Ajout de chunks voisins (±1 chunk, sections adjacentes) pour les questions de synthèse |

### Chaîne de décision agentic (9 étapes)

```
Question utilisateur
    │
    ├─ 1. Validation      Longueur, injection, anonymisation PII
    ├─ 2. Analyse         Classification (10 types), termes clés, reformulation
    ├─ 3. Ambiguïté       → Question de clarification si nécessaire
    ├─ 4. Décomposition   → Sous-questions atomiques pour les questions complexes
    ├─ 5. Planification   Requêtes de recherche + top_k dynamique par type
    ├─ 6. Recherche       Hierarchical Search (4 étapes) ou hybride plat
    ├─ 7. Validation      Couverture : complète / partielle / absente
    ├─ 8. Génération      Réponse ancrée avec citations [chunk_id=...]
    └─ 9. Mémoire         Mise à jour du contexte conversationnel (10 tours max)
```

---

## Prérequis

| Composant | Version | Rôle |
|-----------|---------|------|
| Python | ≥ 3.11 | Langage principal |
| Tesseract OCR | ≥ 5.0 | Reconnaissance de caractères (OCR) |
| Clé API OpenAI | — | Embeddings + LLM (GPT-4o) |

> **Tesseract** doit être installé séparément (voir ci-dessous). Les autres dépendances sont dans `requirements.txt`.

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/votre-utilisateur/rag-assistant-hierarchical.git
cd rag-assistant-hierarchical
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Installer les dépendances Python

```bash
pip install -r requirements.txt
```

### 4. Installer Tesseract OCR

**Windows** :
```
Télécharger l'installeur sur : https://github.com/UB-Mannheim/tesseract/wiki
Installer avec les packs de langues fra + eng.
```

**macOS** :
```bash
brew install tesseract tesseract-lang
```

**Ubuntu / Debian** :
```bash
sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng
```

### 5. Configurer les variables d'environnement

```bash
cp .env.example .env
```

Éditez le fichier `.env` :

```env
# Obligatoire
OPENAI_API_KEY=sk-...

# Chemin vers l'exécutable Tesseract (adapter selon votre OS)
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

# Optionnel — proxy d'entreprise
# HTTPS_PROXY=http://user:password@proxy:8080
```

### 6. Lancer l'application

```bash
streamlit run app.py
# ou via Makefile :
make run
```

L'application est accessible sur `http://localhost:8501`.

---

## Structure du projet

```
rag_assistant_hierarchical/
│
├── app.py                          # Point d'entrée Streamlit (routeur multi-pages)
├── requirements.txt                # Dépendances Python
├── .env.example                    # Template des variables d'environnement
├── Makefile                        # Commandes de développement
│
├── config/
│   └── settings.yaml               # Configuration complète de l'application
│
├── core/                           # Composants transversaux
│   ├── config.py                   # Chargement config + client OpenAI
│   ├── logger.py                   # Logs structurés (stdout + fichier journalier)
│   └── pii_anonymizer.py           # Détection et masquage des données personnelles
│
├── indexing/                       # Pipeline de traitement documentaire
│   ├── pipeline.py                 # Orchestration des 9 étapes
│   ├── section_builder.py          # Construction de l'index de sections
│   ├── ingest/
│   │   └── document_loader.py      # Chargement des fichiers uploadés
│   ├── parsing/
│   │   ├── pdf_parser.py           # Extraction PyMuPDF
│   │   └── ocr_processor.py        # OCR Tesseract
│   ├── vision/
│   │   └── image_describer.py      # Description GPT-4o Vision
│   ├── cleaning/
│   │   └── text_cleaner.py         # Nettoyage et anonymisation PII
│   ├── chunking/
│   │   └── semantic_chunker.py     # Découpage en chunks avec métadonnées de section
│   ├── enrichment/
│   │   └── openai_enricher.py      # Reformulation LLM (optionnel)
│   └── export/
│       └── markdown_exporter.py    # Export Markdown pour audit
│
├── retrieval/                      # Moteurs de recherche
│   ├── vector_store.py             # Interface ChromaDB (chunks)
│   ├── section_store.py            # Interface ChromaDB (sections)
│   ├── hierarchical_search.py      # Recherche hiérarchique 4 étapes
│   ├── hybrid_search.py            # Recherche hybride vector+BM25 (mode plat)
│   ├── bm25_index.py               # BM25 avec expansion de requête
│   ├── diversity_selector.py       # Sélection multi-sections
│   └── structural_boost.py         # Boost par voisinage documentaire
│
├── agent/                          # Chaîne de raisonnement agentic
│   ├── orchestrator.py             # Pipeline de décision en 9 étapes
│   ├── analyzer.py                 # Classification en 10 types de questions
│   ├── decomposer.py               # Décomposition en sous-questions
│   ├── planner.py                  # Plan de recherche + top_k dynamique
│   ├── validator.py                # Validation de la couverture documentaire
│   └── responder.py                # Génération de réponse ancrée avec citations
│
├── memory/
│   └── conversation_memory.py      # Mémoire conversationnelle (10 tours max)
│
├── pages/                          # Pages Streamlit
│   ├── 1_Indexation.py             # Upload, catégorisation, lancement indexation
│   └── 2_Assistant.py              # Interface de chat avec debug et sources
│
└── data/                           # Données générées (exclues du dépôt)
    ├── chromadb/                   # Index ChromaDB persistants
    ├── markdown/                   # Exports Markdown des PDF
    └── temp/                       # Fichiers temporaires de traitement
```

---

## Configuration

Toutes les options sont dans [`config/settings.yaml`](config/settings.yaml). Les paramètres clés :

### Modèles OpenAI

```yaml
openai:
  llm_model: "gpt-4o"                        # Modèle LLM pour l'analyse et la génération
  embedding_model: "text-embedding-3-small"  # Modèle d'embeddings
  temperature: 0.1                           # Faible température pour des réponses déterministes
```

### Chunking

```yaml
chunking:
  chunk_size: 800       # Tokens par chunk
  chunk_overlap: 100    # Chevauchement entre chunks consécutifs
```

### Recherche hybride

```yaml
hybrid_search:
  vector_weight: 0.6         # Poids de la similarité vectorielle
  bm25_weight: 0.4           # Poids de la recherche lexicale BM25
  top_k: 8                   # Nombre de chunks retournés par défaut
  ocr_quality_penalty: 0.15  # Pénalité max pour les chunks à fort taux OCR
```

### Recherche hiérarchique

```yaml
hierarchical_retrieval:
  enabled: true     # Activer/désactiver le mode hiérarchique
  top_sections: 5   # Sections candidates à l'étape 1
  min_sections: 2   # Diversité minimale de sections dans les résultats
```

### top_k dynamique par type de question

```yaml
question_type_top_k:
  lookup: 5                  # Questions ponctuelles (date, nom, chiffre)
  factual: 8                 # Questions factuelles simples
  synthesis: 15              # Synthèses multi-chapitres
  comparison_structured: 15  # Comparaisons structurées
```

### Protection des données personnelles (PII)

```yaml
pii:
  query_anonymization:
    enabled: true   # Anonymise les questions avant envoi au LLM
  document_anonymization:
    enabled: false  # Anonymise les documents à l'indexation (désactivé par défaut)
```

---

## Utilisation

### Page Indexation

1. Glissez un ou plusieurs fichiers PDF.
2. Attribuez une catégorie à chaque document (Général, Technique, Juridique...).
3. Activez ou désactivez les options : **Vision GPT-4o**, **Enrichissement LLM**.
4. Cliquez sur **Démarrer l'indexation**.
5. Consultez le récapitulatif : chunks, sections indexées, fichiers Markdown générés.

### Page Assistant

1. Posez votre question en langage naturel.
2. L'assistant retourne une réponse **ancrée dans les documents indexés** avec :
   - Un badge de couverture : ✅ Complète / 🔶 Partielle / ❌ Absente
   - Les sources utilisées (document, page, section, score)
   - Les sous-questions générées pour les requêtes complexes
3. Activez le **mode audit** (sidebar) pour inspecter : type de question, plan de recherche, timings, cache d'embeddings.

---

## Types de questions reconnus

| Type | Description | Exemple |
|------|-------------|---------|
| `lookup` | Recherche d'une valeur précise | "Quel est le délai de préavis ?" |
| `factual` | Question factuelle simple | "Quelle est la date d'entrée en vigueur ?" |
| `definition` | Définition d'un terme | "Qu'est-ce que le SIRET ?" |
| `procedural` | Description d'un processus | "Comment soumettre une demande ?" |
| `comparative` | Comparaison entre éléments | "Quelle est la différence entre A et B ?" |
| `comparison_structured` | Tableau comparatif | "Comparez les offres X, Y et Z." |
| `synthesis` | Synthèse multi-chapitres | "Résumez les règles applicables." |
| `exceptions_limits` | Exceptions et limites | "Quelles sont les dérogations possibles ?" |
| `temporal_or_versioned` | Évolutions dans le temps | "Comment la règle a-t-elle changé depuis 2022 ?" |
| `general` | Question ouverte | Toute autre question |

---

## Variables d'environnement

| Variable | Obligatoire | Description |
|----------|-------------|-------------|
| `OPENAI_API_KEY` | Oui | Clé API OpenAI |
| `TESSERACT_CMD` | Si OCR | Chemin vers l'exécutable Tesseract |
| `HTTPS_PROXY` | Non | Proxy d'entreprise (HTTPS) |
| `HTTP_PROXY` | Non | Proxy d'entreprise (HTTP) |
| `NO_PROXY` | Non | Adresses à exclure du proxy |

---

## Commandes Makefile

```bash
make install      # Installe les dépendances Python
make setup        # Installation complète + création du .env
make run          # Lance l'application Streamlit
make check        # Vérifie la configuration (clé API, Tesseract)
make clean        # Supprime les caches Python (__pycache__, .pyc)
make clean-data   # Réinitialise les données indexées (ChromaDB, Markdown)
make clean-logs   # Supprime les fichiers de log
```

---

## Détails techniques

### Cache d'embeddings

Les embeddings des requêtes sont mis en cache en mémoire (LRU, 256 entrées) pour éviter les appels redondants à l'API OpenAI lors d'une session de chat. Le cache est visible dans le mode debug.

### ID de section

L'identifiant de section est un hash stable de `source + section_path`, garantissant la cohérence entre les indexations successives du même document.

### Texte représentatif d'une section

Pour construire l'index de sections, les 1 à 3 premiers chunks d'une section sont concaténés et tronqués à 600 tokens. Ce texte représentatif sert de support à la recherche vectorielle et BM25 de l'étape 1.

### Expansion de requête BM25

L'index BM25 applique automatiquement :
- **Acronymes** : 51+ acronymes français/business → formes développées
- **Synonymes** : 20+ groupes de termes équivalents
- **Pluriels** : variantes morphologiques de base

### Boost structurel

Pour les questions de synthèse ou de comparaison, des chunks voisins sont ajoutés :
- **Voisins de chunk** : chunks ±1 dans la même section
- **Voisins de section** : sections adjacentes par numérotation (ex. "2.3" → "2.2", "2.4")

Le score final est recalculé :
```
final_score = (1 - weight) × hybrid_score + weight × structural_score
```

---

## Dépendances

| Bibliothèque | Usage |
|---|---|
| `streamlit` | Interface web multi-pages |
| `openai` | Embeddings + LLM (GPT-4o) |
| `chromadb` | Base vectorielle persistante |
| `PyMuPDF` | Extraction PDF (texte + images) |
| `pytesseract` | Interface Python pour Tesseract OCR |
| `Pillow` | Traitement d'images |
| `rank-bm25` | Algorithme BM25 Okapi |
| `tiktoken` | Comptage de tokens OpenAI |
| `httpx` | Client HTTP avec support proxy |
| `tenacity` | Retry avec backoff exponentiel |
| `pyyaml` | Lecture de la configuration YAML |
| `python-dotenv` | Chargement des variables `.env` |

---

## Licence

Ce projet est distribué sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.
