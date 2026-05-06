"""
Tier 3 — Pipeline Architecture for Scale
فصل الفهرسة (تتم مرة واحدة) عن البحث (يتم لكل query)

المشكلة: الـ pipeline الأساسي يحسب embeddings كل مرة — مكلف.
الحل: نحسب الـ embeddings و الـ entities مرة واحدة، نحفظها على القرص،
      ثم نحمّل الـ index الجاهز عند البحث.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy

from semantic_pipeline import compute_embeddings, enrich_with_entities


class Indexer:
    """يبني فهرس قابل للإعادة من corpus نصوص.

    الاستخدام:
        indexer = Indexer(tokenizer, model)
        indexer.build(corpus_texts)
        indexer.save("./my_index/")
    """

    def __init__(self, tokenizer, model, spacy_model='en_core_web_sm'):
        self.tokenizer = tokenizer
        self.model = model
        self.spacy_model_name = spacy_model
        self.nlp = None  # نحمّله عند الحاجة فقط

        # حالة الفهرس
        self.embeddings = None
        self.texts = None
        self.entity_df = None

    def _ensure_spacy(self):
        if self.nlp is None:
            self.nlp = spacy.load(self.spacy_model_name)

    def _extract_entities(self, texts, start_index=0):
        """يستخرج الكيانات من نصوص مع إمكانية تحديد بداية text_index.

        start_index مهم عند الإضافة الإضافية (للحفاظ على ترقيم متسلسل).
        """
        self._ensure_spacy()
        rows = []
        for i, text in enumerate(texts):
            doc = self.nlp(text)
            for ent in doc.ents:
                rows.append({
                    'text_index': start_index + i,
                    'entity_text': ent.text,
                    'entity_label': ent.label_
                })
        return pd.DataFrame(
            rows, columns=['text_index', 'entity_text', 'entity_label']
        )

    def build(self, corpus_texts):
        """يبني الفهرس من الصفر."""
        print(f"[Indexer] Computing embeddings for {len(corpus_texts)} texts...")
        t0 = time.time()
        self.embeddings = compute_embeddings(
            corpus_texts, self.tokenizer, self.model
        )
        print(f"[Indexer] Embeddings done in {time.time()-t0:.2f}s")

        print(f"[Indexer] Extracting entities...")
        t0 = time.time()
        self.entity_df = self._extract_entities(corpus_texts)
        print(f"[Indexer] Entities done in {time.time()-t0:.2f}s "
              f"({len(self.entity_df)} entities)")

        self.texts = list(corpus_texts)
        return self

    def add_documents(self, new_texts):
        """يضيف وثائق جديدة دون إعادة حساب الموجودة.

        هذا هو الفرق الحقيقي عن الـ pipeline الأصلي:
        نحسب فقط الجديد، ونضمّه للفهرس القائم.
        """
        if self.embeddings is None:
            raise RuntimeError("Index not built yet. Call build() first.")

        print(f"[Indexer] Adding {len(new_texts)} new documents...")

        # حساب embeddings للجديد فقط
        new_embeddings = compute_embeddings(
            new_texts, self.tokenizer, self.model
        )

        # استخراج الكيانات بترقيم يكمل الموجود
        start_index = len(self.texts)
        new_entities = self._extract_entities(new_texts, start_index=start_index)

        # دمج
        self.embeddings = np.vstack([self.embeddings, new_embeddings])
        self.entity_df = pd.concat(
            [self.entity_df, new_entities], ignore_index=True
        )
        self.texts.extend(new_texts)

        return self

    def save(self, index_dir):
        """يحفظ الفهرس على القرص.

        البنية:
            index_dir/
                embeddings.npy     # المصفوفة العددية
                texts.json         # قائمة النصوص
                entities.csv       # DataFrame الكيانات
                metadata.json      # معلومات (نموذج، حجم، إلخ)
        """
        path = Path(index_dir)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / 'embeddings.npy', self.embeddings)

        with open(path / 'texts.json', 'w', encoding='utf-8') as f:
            json.dump(self.texts, f, ensure_ascii=False)

        self.entity_df.to_csv(path / 'entities.csv', index=False)

        metadata = {
            'n_documents': len(self.texts),
            'embedding_dim': int(self.embeddings.shape[1]),
            'n_entities': len(self.entity_df),
            'spacy_model': self.spacy_model_name,
        }
        with open(path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"[Indexer] Saved index to {path}/")
        print(f"  - {metadata['n_documents']} documents")
        print(f"  - embeddings: {self.embeddings.shape}")
        print(f"  - {metadata['n_entities']} entities")


class Searcher:
    """يحمّل فهرسًا مبنيًا مسبقًا ويجري البحث.

    الفرق المهم: لا يحتاج DistilBERT model لإعادة حساب الـ corpus.
    يحتاجه فقط لتحويل الـ query إلى embedding.
    """

    def __init__(self, index_dir, tokenizer=None, model=None):
        path = Path(index_dir)
        if not path.exists():
            raise FileNotFoundError(f"Index directory {path} not found")

        # تحميل الفهرس
        self.embeddings = np.load(path / 'embeddings.npy')

        with open(path / 'texts.json', 'r', encoding='utf-8') as f:
            self.texts = json.load(f)

        self.entity_df = pd.read_csv(path / 'entities.csv')

        with open(path / 'metadata.json') as f:
            self.metadata = json.load(f)

        # tokenizer و model مطلوبان فقط للـ query (اختياري عند الإنشاء)
        self.tokenizer = tokenizer
        self.model = model

        # تطبيع مسبق للسرعة (نحسبه مرة واحدة)
        self._normalized_corpus = self.embeddings / (
            np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9
        )

        print(f"[Searcher] Loaded index: {self.metadata}")

    def set_query_model(self, tokenizer, model):
        """يحدد الموديل المستخدم لـ embedding الـ query.

        يسمح بتحميل الفهرس أولاً ثم الموديل لاحقًا حسب الحاجة.
        """
        self.tokenizer = tokenizer
        self.model = model

    def search(self, query, top_k=5):
        """يبحث ويُغني النتائج بالكيانات.

        Args:
            query: نص السؤال.
            top_k: عدد النتائج.

        Returns:
            list of dicts (text, similarity, entities).
        """
        if self.tokenizer is None or self.model is None:
            raise RuntimeError(
                "Query model not set. Call set_query_model() or pass to __init__."
            )

        # embedding الـ query فقط (سريع)
        query_emb = compute_embeddings([query], self.tokenizer, self.model)[0]

        # تشابه باستخدام المصفوفة المطبَّعة المحفوظة
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
        similarities = self._normalized_corpus @ query_norm

        # top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        search_results = [
            (self.texts[i], float(similarities[i])) for i in top_indices
        ]

        # إغناء بالكيانات
        return enrich_with_entities(search_results, self.entity_df, self.texts)


def benchmark_comparison(corpus_texts, queries, tokenizer, model,
                          index_dir='./benchmark_index'):
    """مقارنة سرعة on-the-fly مقابل pre-computed.

    On-the-fly: تحسب embeddings الـ corpus لكل query (سيناريو ساذج)
    Pre-computed: تحسب مرة، ثم تستخدم الفهرس
    """
    print("\n" + "="*70)
    print("BENCHMARK")
    print("="*70)

    # السيناريو 1: on-the-fly (مرعب لكنه يوضح المشكلة)
    print("\n[A] On-the-fly: recompute corpus embeddings for each query")
    t_naive_start = time.time()
    for query in queries:
        # في كل query، نحسب corpus + query من جديد
        _ = compute_embeddings(corpus_texts, tokenizer, model)
        _ = compute_embeddings([query], tokenizer, model)
    t_naive = time.time() - t_naive_start
    print(f"  Total time: {t_naive:.2f}s for {len(queries)} queries")
    print(f"  Per query: {t_naive/len(queries):.2f}s")

    # السيناريو 2: pre-computed
    print("\n[B] Pre-computed: build index once, search many times")
    t_index_start = time.time()
    indexer = Indexer(tokenizer, model)
    indexer.build(corpus_texts)
    indexer.save(index_dir)
    t_index = time.time() - t_index_start
    print(f"  One-time indexing: {t_index:.2f}s")

    searcher = Searcher(index_dir, tokenizer, model)
    t_search_start = time.time()
    for query in queries:
        _ = searcher.search(query, top_k=5)
    t_search = time.time() - t_search_start
    print(f"  Search time: {t_search:.2f}s for {len(queries)} queries")
    print(f"  Per query: {t_search/len(queries):.4f}s")

    # ملخص
    print("\n--- Summary ---")
    print(f"On-the-fly per query:    {t_naive/len(queries):.2f}s")
    print(f"Pre-computed per query:  {t_search/len(queries):.4f}s")
    print(f"Speedup: {(t_naive/len(queries)) / (t_search/len(queries)):.1f}x")
    print("\nTrade-off: pre-computed pays a one-time cost upfront,")
    print("then every query is dramatically faster. This is essential at scale.")


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel
    from semantic_pipeline import load_and_preprocess

    # إعداد
    df = load_and_preprocess("data/climate_articles.csv")
    corpus_texts = df['text'].tolist()

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    # عرض 1: بناء فهرس وحفظه
    print("\n=== Building and saving index ===")
    indexer = Indexer(tokenizer, model)
    indexer.build(corpus_texts)
    indexer.save("./climate_index")

    # عرض 2: تحميل الفهرس والبحث
    print("\n=== Loading index and searching ===")
    searcher = Searcher("./climate_index", tokenizer, model)

    with open("data/example_queries.txt") as f:
        queries = [line.strip() for line in f if line.strip()]

    for query in queries:
        print(f"\nQuery: {query}")
        results = searcher.search(query, top_k=3)
        for rank, r in enumerate(results, 1):
            print(f"  {rank}. [{r['similarity']:.4f}] {r['text'][:80]}...")
            print(f"     Entities: {r['entities'][:3]}")

    # عرض 3: إضافة وثائق جديدة
    print("\n=== Adding new documents incrementally ===")
    new_docs = [
        "The European Union announced new carbon border tariffs in 2025.",
        "Coral reefs in the Pacific show signs of unprecedented bleaching."
    ]
    indexer.add_documents(new_docs)
    indexer.save("./climate_index")  # إعادة الحفظ بعد التحديث
    print(f"Index now has {len(indexer.texts)} documents")

    # عرض 4: benchmark
    # ملاحظة: على corpus صغير، on-the-fly عمليًا، لكن مع ١٠٠٠ وثيقة
    # وبحث متكرر، الفرق هائل.
    benchmark_comparison(
        corpus_texts[:50],  # عينة أصغر للسرعة في الـ demo
        queries,
        tokenizer,
        model,
        index_dir='./bench_index'
    )
