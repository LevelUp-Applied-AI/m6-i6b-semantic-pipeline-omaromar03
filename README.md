# Integration 6B — NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline combining named entity recognition and embedding-based semantic search on a climate article corpus.

## Objectives

- Load and preprocess a text corpus for NLP processing
- Extract named entities using spaCy
- Compute DistilBERT embeddings for semantic search
- Implement cosine-similarity-based semantic search
- Enrich search results with extracted entities
- Demonstrate and analyze the full pipeline

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

DistilBERT uses PyTorch. `torch` is listed in `requirements.txt` (version 2.4 or higher) and `pip install` will download the correct version for your computer automatically. The first time you run DistilBERT, ~250 MB of model files will be downloaded and cached (saved) on your computer. After the first time, the model loads from the cache on your computer.

## Data

- `data/climate_articles.csv` — Climate article corpus
- `data/example_queries.txt` — Three example search queries for pipeline demonstration

## Tasks

Complete all six functions in `semantic_pipeline.py`:

1. **`load_and_preprocess(filepath)`** — Load the dataset and prepare texts
2. **`run_ner(texts)`** — Extract named entities using spaCy
3. **`compute_embeddings(texts, tokenizer, model)`** — Compute DistilBERT embeddings for all texts
4. **`semantic_search(query, corpus_embeddings, corpus_texts, top_k=5)`** — Find the most similar texts
5. **`enrich_with_entities(search_results, entity_df, corpus_texts)`** — Add NER entities to search results (uses `corpus_texts` to map result text → text_index)
6. **`demonstrate_pipeline(corpus_df, entity_df, embeddings, queries, tokenizer, model)`** — Run the full pipeline on example queries (tokenizer/model loaded once in `__main__` and injected)

## Submission

1. Create a branch named `integration-6b-semantic-pipeline`
2. Complete all functions in `semantic_pipeline.py`
3. Run `pytest tests/ -v` to verify your work
4. Open a PR to `main` — the autograder will run automatically
5. Your PR description must include:
   - Pipeline demo output for 3 queries
   - Semantic vs. keyword search comparison
   - Production improvement proposals
   - Paste your PR URL into TalentLMS → Module 6 Week B → Integration 6B to submit this assignment

Resubmissions are accepted through Saturday of the assignment week.

---

## Challenge Extensions

Three optional extensions are implemented in separate modules. Each builds on `semantic_pipeline.py` and can be run independently from the project root.

### Tier 1 — Hybrid Search (`hybrid_search.py`)

Combines semantic search (DistilBERT) with keyword search (TF-IDF) using a weighted score:

```
hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score
```

Both score sets are min-max normalized before combining so that one signal does not dominate the other.

**Run it:**

```bash
python hybrid_search.py
```

Sweeps `alpha` over `{0.3, 0.5, 0.7, 1.0}` for each example query, prints top-5 results per setting, and reports which results stay stable vs. shift position across alpha values.

**Key functions:**
- `build_tfidf_index(corpus_texts)` — Fits a TF-IDF vectorizer (unigrams + bigrams, English stopwords)
- `tfidf_search(query, ...)` — Pure keyword search baseline
- `hybrid_search(query_text, query_emb, ...)` — Weighted combination
- `compare_alphas(...)` — Sweeps alpha values for analysis

### Tier 2 — Entity-Aware Search (`entity_aware_search.py`)

Uses the NER output as a structured signal to refine semantic search results.

**Run it:**

```bash
python entity_aware_search.py
```

Demonstrates two strategies on the example queries:

1. **Filter by entity type** — `search_with_entity_filter(...)` retrieves a wider semantic pool (default 50), then keeps only documents containing entities of a required label (e.g., `ORG`, `GPE`, `PERSON`). Filtering on the wider pool avoids returning empty results when the top-5 lacks the required label.

2. **Boost by specific entity** — `search_with_entity_boost(...)` adds a constant (default 0.15) to the similarity score of any document mentioning a target entity (e.g., boost `IPCC` for climate-policy queries).

**Helpers:**
- `get_available_labels(entity_df)` — Counts of each entity label in the corpus
- `get_top_entities(entity_df, label='ORG')` — Most frequent entities, optionally filtered by label

### Tier 3 — Scalable Architecture (`scalable_pipeline.py`)

Separates one-time **indexing** from per-query **searching** so the pipeline can scale beyond the on-the-fly approach.

**Run it:**

```bash
python scalable_pipeline.py
```

Builds an index, saves it to `./climate_index/`, reloads it, runs the example queries, demonstrates incremental document addition, and benchmarks against the on-the-fly approach.

**Index layout on disk:**

```
climate_index/
├── embeddings.npy     # (n, 768) numpy array
├── texts.json         # parallel list of source texts
├── entities.csv       # NER results with text_index
└── metadata.json      # n_documents, embedding_dim, model name
```

**Key classes:**

- **`Indexer`** — Builds and persists the index.
  - `build(corpus_texts)` — Computes embeddings + entities for the full corpus
  - `add_documents(new_texts)` — Adds new documents without recomputing existing ones
  - `save(index_dir)` — Writes the index to disk

- **`Searcher`** — Loads a pre-built index and serves queries.
  - Loads embeddings, texts, and entities from disk; pre-normalizes the corpus matrix once for fast cosine similarity
  - Only requires the DistilBERT model to embed the query (not the corpus)
  - `search(query, top_k=5)` returns enriched results

**Scaling notes (toward 1M+ documents):** the included `benchmark_comparison(...)` shows the speedup on a small sample. For production scale, the linear-scan cosine similarity in numpy should be replaced with an approximate-nearest-neighbor index (FAISS, ScaNN, or a managed vector DB), and embedding computation should run in batches on GPU. This previews the retrieval-augmented systems in Module 8.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.