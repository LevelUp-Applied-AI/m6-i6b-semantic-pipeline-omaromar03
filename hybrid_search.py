"""
Tier 1 — Hybrid Search
دمج البحث الدلالي (DistilBERT) مع البحث بالكلمات المفتاحية (TF-IDF)

الفكرة:
- البحث الدلالي ممتاز للمعنى والمرادفات لكن قد يفوّت كلمات دقيقة
- TF-IDF ممتاز للمطابقة الحرفية لكنه لا يفهم المرادفات
- الدمج بمعادلة موزونة يجمع نقاط القوة في الاثنين
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# نستورد دوال الـ pipeline الأصلية
from semantic_pipeline import compute_embeddings, semantic_search


def build_tfidf_index(corpus_texts):
    """بناء فهرس TF-IDF من نصوص الـ corpus.

    Args:
        corpus_texts: List of strings.

    Returns:
        (vectorizer, tfidf_matrix) — نحتاج الاثنين:
        - vectorizer لتحويل أي query جديد بنفس المفردات
        - tfidf_matrix هي تمثيل الـ corpus نفسه
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words='english',     # إزالة الكلمات الشائعة (the, is, and...)
        ngram_range=(1, 2),       # كلمات مفردة + ثنائيات لتقاط العبارات
        max_features=10000        # حد أقصى لحجم المفردات
    )
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    return vectorizer, tfidf_matrix


def tfidf_search(query, vectorizer, tfidf_matrix, corpus_texts, top_k=5):
    """بحث بالكلمات المفتاحية باستخدام TF-IDF.

    Args:
        query: string — السؤال الخام (نص).
        vectorizer: TfidfVectorizer مدرّب.
        tfidf_matrix: مصفوفة TF-IDF للـ corpus.
        corpus_texts: قائمة النصوص الأصلية.
        top_k: عدد النتائج.

    Returns:
        List of (text, score) tuples.
    """
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(corpus_texts[i], float(similarities[i])) for i in top_indices]


def hybrid_search(query_text, query_emb, corpus_embeddings, vectorizer,
                  tfidf_matrix, corpus_texts, alpha=0.5, top_k=5):
    """البحث الهجين: دمج النتيجتين بمعادلة موزونة.

    hybrid_score = alpha * semantic_score + (1 - alpha) * tfidf_score

    Args:
        query_text: السؤال كنص (للـ TF-IDF).
        query_emb: embedding السؤال (للبحث الدلالي).
        corpus_embeddings: مصفوفة الـ embeddings.
        vectorizer, tfidf_matrix: من build_tfidf_index.
        corpus_texts: قائمة النصوص.
        alpha: وزن البحث الدلالي (0=tfidf فقط، 1=semantic فقط).
        top_k: عدد النتائج.

    Returns:
        List of (text, hybrid_score) tuples.
    """
    # 1) حساب درجات التشابه الدلالي لكل الـ corpus
    query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    corpus_norms = corpus_embeddings / (
        np.linalg.norm(corpus_embeddings, axis=1, keepdims=True) + 1e-9
    )
    semantic_scores = corpus_norms @ query_norm

    # 2) حساب درجات TF-IDF لكل الـ corpus
    query_vec = vectorizer.transform([query_text])
    tfidf_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # 3) تطبيع كل مجموعة لنفس النطاق [0,1] قبل الدمج
    # (لأن semantic عادة بين 0.5-0.95 لكن tfidf قد يكون 0-0.3)
    def normalize(scores):
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min < 1e-9:
            return np.zeros_like(scores)
        return (scores - s_min) / (s_max - s_min)

    sem_norm = normalize(semantic_scores)
    tfidf_norm = normalize(tfidf_scores)

    # 4) الدمج الموزون
    hybrid_scores = alpha * sem_norm + (1 - alpha) * tfidf_norm

    # 5) ترتيب وأخذ top_k
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]
    return [(corpus_texts[i], float(hybrid_scores[i])) for i in top_indices]


def compare_alphas(query_text, query_emb, corpus_embeddings, vectorizer,
                   tfidf_matrix, corpus_texts, alphas=(0.3, 0.5, 0.7, 1.0),
                   top_k=5):
    """مقارنة نتائج alpha مختلفة لنفس السؤال.

    Returns:
        Dict مفتاحه alpha وقيمته قائمة (text, score).
    """
    results = {}
    for alpha in alphas:
        results[alpha] = hybrid_search(
            query_text, query_emb, corpus_embeddings,
            vectorizer, tfidf_matrix, corpus_texts,
            alpha=alpha, top_k=top_k
        )
    return results


def analyze_position_changes(results_by_alpha):
    """يحلل كيف تتغير ترتيبات النتائج عبر قيم alpha المختلفة.

    Args:
        results_by_alpha: من compare_alphas.

    Returns:
        قاموس فيه: stable_results (نصوص ظهرت في كل alpha)،
                   changed_positions (نصوص تغيّر ترتيبها).
    """
    # نأخذ أول 50 حرف كمعرّف مختصر للنص
    rankings = {}
    for alpha, results in results_by_alpha.items():
        for rank, (text, score) in enumerate(results):
            key = text[:50]
            if key not in rankings:
                rankings[key] = {}
            rankings[key][alpha] = rank

    stable = []
    changed = []
    for text_key, alpha_ranks in rankings.items():
        if len(alpha_ranks) == len(results_by_alpha):  # ظهر في كل alpha
            ranks = list(alpha_ranks.values())
            if max(ranks) - min(ranks) == 0:
                stable.append(text_key)
            else:
                changed.append((text_key, alpha_ranks))

    return {'stable': stable, 'changed': changed}


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel
    from semantic_pipeline import load_and_preprocess

    # تحميل البيانات والموديل
    df = load_and_preprocess("data/climate_articles.csv")
    corpus_texts = df['text'].tolist()

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    print("Computing semantic embeddings...")
    embeddings = compute_embeddings(corpus_texts, tokenizer, model)

    print("Building TF-IDF index...")
    vectorizer, tfidf_matrix = build_tfidf_index(corpus_texts)

    # تحميل الأسئلة
    with open("data/example_queries.txt") as f:
        queries = [line.strip() for line in f if line.strip()]

    # تشغيل المقارنة على كل سؤال
    for query in queries:
        print(f"\n{'='*70}")
        print(f"QUERY: {query}")
        print('='*70)

        query_emb = compute_embeddings([query], tokenizer, model)[0]
        results_by_alpha = compare_alphas(
            query, query_emb, embeddings, vectorizer, tfidf_matrix, corpus_texts
        )

        for alpha, results in results_by_alpha.items():
            label = (f"alpha={alpha} "
                     f"({'pure semantic' if alpha == 1.0 else 'hybrid'})")
            print(f"\n--- {label} ---")
            for rank, (text, score) in enumerate(results, 1):
                print(f"  {rank}. [{score:.4f}] {text[:80]}...")

        # تحليل تغيّر المواقع
        analysis = analyze_position_changes(results_by_alpha)
        print(f"\nStable results across all alphas: {len(analysis['stable'])}")
        print(f"Results that changed position: {len(analysis['changed'])}")
