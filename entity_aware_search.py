"""
Tier 2 — Entity-Aware Search
استخدام الكيانات المستخرجة (NER) لتحسين البحث الدلالي

نقدم ميزتين:
1. فلترة بنوع الكيان (مثلاً: نتائج تذكر منظمات فقط)
2. تعزيز الدرجة لنتائج تذكر كيان محدد (مثلاً: تعزيز "IPCC")
"""

import numpy as np
from semantic_pipeline import semantic_search, enrich_with_entities


def search_with_entity_filter(query_emb, corpus_embeddings, corpus_texts,
                               entity_df, required_label, top_k=5,
                               search_pool=50):
    """بحث دلالي ثم فلترة على نوع كيان معين.

    استراتيجية: نسحب pool أكبر من النتائج الدلالية (مثلاً 50)،
    ثم نفلتر للحفاظ فقط على الوثائق التي تحتوي على الـ label المطلوب،
    ثم نأخذ أعلى top_k.

    Args:
        query_emb: embedding السؤال.
        corpus_embeddings: مصفوفة الـ embeddings.
        corpus_texts: قائمة النصوص.
        entity_df: DataFrame من run_ner.
        required_label: مثلاً 'ORG', 'GPE', 'PERSON'.
        top_k: عدد النتائج النهائية.
        search_pool: عدد النتائج المسحوبة قبل الفلترة.

    Returns:
        List of (text, score) tuples.
    """
    # 1) نسحب pool واسع من النتائج الدلالية
    initial_results = semantic_search(
        query_emb, corpus_embeddings, corpus_texts, top_k=search_pool
    )

    # 2) نحدد أي text_index تحتوي على الـ label المطلوب
    indices_with_label = set(
        entity_df[entity_df['entity_label'] == required_label]['text_index'].unique()
    )

    # 3) نفلتر النتائج
    filtered = []
    for text, score in initial_results:
        text_idx = corpus_texts.index(text)
        if text_idx in indices_with_label:
            filtered.append((text, score))
        if len(filtered) >= top_k:
            break

    return filtered


def search_with_entity_boost(query_emb, corpus_embeddings, corpus_texts,
                              entity_df, boost_entity, boost_factor=0.15,
                              top_k=5):
    """بحث دلالي مع تعزيز الدرجة للوثائق التي تذكر كيان محدد.

    مثلاً: للسؤال عن سياسة المناخ، نعزّز الوثائق التي تذكر 'IPCC' بـ 0.15.

    Args:
        query_emb: embedding السؤال.
        corpus_embeddings: مصفوفة الـ embeddings.
        corpus_texts: قائمة النصوص.
        entity_df: DataFrame من run_ner.
        boost_entity: نص الكيان المراد تعزيزه (case-insensitive).
        boost_factor: مقدار الإضافة للدرجة (0.1-0.3 معقول).
        top_k: عدد النتائج.

    Returns:
        List of (text, boosted_score) tuples.
    """
    # 1) نحسب التشابه الدلالي لكل الـ corpus
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    corpus_norms = corpus_embeddings / (
        np.linalg.norm(corpus_embeddings, axis=1, keepdims=True) + 1e-9
    )
    similarities = corpus_norms @ query_norm

    # 2) نحدد أي text_index يذكر الكيان المعزَّز
    boost_lower = boost_entity.lower()
    matching_rows = entity_df[
        entity_df['entity_text'].str.lower().str.contains(boost_lower, na=False)
    ]
    boosted_indices = set(matching_rows['text_index'].unique())

    # 3) نطبّق التعزيز
    boosted_scores = similarities.copy()
    for idx in boosted_indices:
        if idx < len(boosted_scores):
            boosted_scores[idx] += boost_factor

    # 4) ترتيب وإخراج
    top_indices = np.argsort(boosted_scores)[::-1][:top_k]
    return [(corpus_texts[i], float(boosted_scores[i])) for i in top_indices]


def get_available_labels(entity_df):
    """يرجّع جميع أنواع الكيانات الموجودة في الـ corpus مع عددها.

    مفيد لاستكشاف ما يمكن الفلترة عليه.
    """
    counts = entity_df['entity_label'].value_counts()
    return counts.to_dict()


def get_top_entities(entity_df, label=None, n=20):
    """يرجّع أكثر الكيانات تكرارًا (اختياريًا من label محدد).

    مفيد لاكتشاف كيانات شائعة مثل 'IPCC' لاستخدامها في الـ boost.
    """
    df = entity_df
    if label:
        df = df[df['entity_label'] == label]

    counts = df['entity_text'].value_counts().head(n)
    return counts.to_dict()


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel
    from semantic_pipeline import (
        load_and_preprocess, run_ner, compute_embeddings
    )

    # إعداد
    df = load_and_preprocess("data/climate_articles.csv")
    corpus_texts = df['text'].tolist()

    print("Running NER...")
    entity_df = run_ner(corpus_texts)

    print("Loading model and computing embeddings...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    embeddings = compute_embeddings(corpus_texts, tokenizer, model)

    # استكشاف الكيانات المتاحة
    print("\n--- Available entity labels ---")
    print(get_available_labels(entity_df))

    print("\n--- Top organizations in corpus ---")
    print(get_top_entities(entity_df, label='ORG', n=10))

    # تحميل الأسئلة
    with open("data/example_queries.txt") as f:
        queries = [line.strip() for line in f if line.strip()]

    # عرض كل ميزة على السؤال الأول
    test_query = queries[0]
    print(f"\n{'='*70}")
    print(f"DEMO QUERY: {test_query}")
    print('='*70)

    query_emb = compute_embeddings([test_query], tokenizer, model)[0]

    # 1) Baseline: بحث دلالي عادي
    print("\n[1] Baseline semantic search:")
    baseline = semantic_search(query_emb, embeddings, corpus_texts, top_k=5)
    for rank, (text, score) in enumerate(baseline, 1):
        print(f"  {rank}. [{score:.4f}] {text[:80]}...")

    # 2) فلترة على ORG
    print("\n[2] Filtered by ORG (must mention an organization):")
    filtered = search_with_entity_filter(
        query_emb, embeddings, corpus_texts, entity_df,
        required_label='ORG', top_k=5
    )
    for rank, (text, score) in enumerate(filtered, 1):
        print(f"  {rank}. [{score:.4f}] {text[:80]}...")

    # 3) تعزيز "IPCC"
    print("\n[3] Boosted for documents mentioning 'IPCC':")
    boosted = search_with_entity_boost(
        query_emb, embeddings, corpus_texts, entity_df,
        boost_entity='IPCC', boost_factor=0.15, top_k=5
    )
    for rank, (text, score) in enumerate(boosted, 1):
        print(f"  {rank}. [{score:.4f}] {text[:80]}...")
