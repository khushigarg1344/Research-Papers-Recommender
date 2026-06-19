# models/paper_recommender.py
import os
import pandas as pd

# Lazy imports for heavy libs — only when recommend_papers is called
_sentence_model = None
_paper_embeddings = None
_papers_df = None

def _find_csv():
    """Look for papers.csv in a few common locations relative to this file."""
    here = os.path.dirname(os.path.abspath(__file__))          # .../models
    candidates = [
        os.path.join(here, "papers.csv"),                      # models/papers.csv
        os.path.join(here, "..", "papers.csv"),                # project_root/papers.csv
        os.path.join(here, "..", "data", "papers.csv"),        # project_root/data/papers.csv
        os.path.join(os.getcwd(), "papers.csv"),               # working dir
    ]
    for p in candidates:
        p = os.path.abspath(p)
        if os.path.isfile(p):
            return p
    return None

def _load_papers_df():
    global _papers_df
    if _papers_df is not None:
        return _papers_df

    csv_path = _find_csv()
    if csv_path:
        try:
            df = pd.read_csv(csv_path)
            # Basic validation: required columns
            if not set(["title", "abstract", "subject", "link"]).issubset(df.columns):
                # try to handle common alternate header names
                colmap = {}
                if "area" in df.columns:
                    colmap["area"] = "subject"
                if "url" in df.columns:
                    colmap["url"] = "link"
                df = df.rename(columns=colmap)
            # Now ensure columns exist, else fill
            for c in ["title", "abstract", "subject", "link"]:
                if c not in df.columns:
                    df[c] = ""
            _papers_df = df
            return _papers_df
        except Exception as e:
            print(f"[paper_recommender] Error reading CSV ({csv_path}): {e}")
            # fall through to fallback
    # Fallback: small sample dataframe
    sample = [
        {
            "title": "BioBERT: Biomedical Language Model",
            "abstract": "Pretrained language model for biomedical text.",
            "subject": "NLP",
            "link": "https://arxiv.org/abs/1901.08746"
        },
        {
            "title": "Deep Learning for Image Classification",
            "abstract": "CNN-based image recognition methods for classification tasks.",
            "subject": "Computer Vision",
            "link": "https://arxiv.org/abs/1804.02767"
        },
        {
            "title": "AI in Cybersecurity: Intrusion Detection",
            "abstract": "Uses AI models for detecting intrusions and anomalies.",
            "subject": "Cyber Security",
            "link": "https://arxiv.org/abs/2007.08962"
        },
        {
            "title": "Graph Neural Networks Survey",
            "abstract": "Survey of graph neural networks and applications.",
            "subject": "Machine Learning",
            "link": "https://arxiv.org/abs/1901.00596"
        },
        {
            "title": "Transformers for Machine Translation",
            "abstract": "Attention-based transformer models used in translation.",
            "subject": "NLP",
            "link": "https://arxiv.org/abs/1706.03762"
        }
    ]
    df = pd.DataFrame(sample)
    _papers_df = df
    print("[paper_recommender] Warning: papers.csv not found — using fallback sample dataset.")
    return _papers_df

def _ensure_model_loaded():
    global _sentence_model, _paper_embeddings, _papers_df
    if _sentence_model is None:
        try:
            from sentence_transformers import SentenceTransformer, util
            _sentence_model = SentenceTransformer('all-MiniLM-L6-v2')  # small & CPU-friendly
            _papers_df = _load_papers_df()
            # Compute embeddings for abstracts (handle empty abstracts)
            abstracts = _papers_df["abstract"].fillna("").astype(str).tolist()
            if len(abstracts) == 0:
                _paper_embeddings = None
            else:
                _paper_embeddings = _sentence_model.encode(abstracts, convert_to_tensor=True)
        except Exception as e:
            # If model fails to load, set to None and print helpful error (won't crash import)
            print(f"[paper_recommender] Failed to load sentence-transformers model: {e}")
            _sentence_model = None
            _paper_embeddings = None

def recommend_papers(query_text, top_n=5):
    """
    Returns list of dicts: {title, subject, link, score}
    This function is safe to call even if papers.csv or model is missing.
    """
    # Basic input cleanup
    if not query_text or not str(query_text).strip():
        return []

    _ensure_model_loaded()

    # If model or embeddings are not available, return simple text-match fallback
    if _sentence_model is None or _paper_embeddings is None:
        df = _load_papers_df()
        # quick TF-IDF-like fallback using substring match or simple scoring
        q = str(query_text).lower()
        scores = []
        for _, row in df.iterrows():
            text = (str(row.get("title","")) + " " + str(row.get("abstract",""))).lower()
            score = 0
            if q in text:
                score += 10
            # count overlap of words
            score += sum(1 for w in q.split() if w in text)
            scores.append(score)
        df["score_tmp"] = scores
        df_sorted = df.sort_values("score_tmp", ascending=False).head(top_n)
        results = []
        for _, r in df_sorted.iterrows():
            results.append({
                "title": r.get("title",""),
                "subject": r.get("subject",""),
                "link": r.get("link",""),
                "score": float(r.get("score_tmp", 0))
            })
        return results

    # Normal path: semantic similarity with sentence-transformers
    try:
        from sentence_transformers import util
        q_emb = _sentence_model.encode(str(query_text), convert_to_tensor=True)
        scores = util.cos_sim(q_emb, _paper_embeddings)[0]  # tensor
        top = scores.topk(min(top_n, len(scores)))
        results = []
        for score_tensor, idx in zip(top[0], top[1]):
            idx = int(idx)
            score = float(score_tensor)
            row = _papers_df.iloc[idx]
            results.append({
                "title": row.get("title",""),
                "subject": row.get("subject",""),
                "link": row.get("link",""),
                "score": score
            })
        return results
    except Exception as e:
        print(f"[paper_recommender] Error during similarity search: {e}")
        return []
