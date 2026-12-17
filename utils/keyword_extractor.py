import os
import re
from collections import Counter

kw_model = None

def _get_keyword_model():
    global kw_model
    if kw_model is None:
        from keybert import KeyBERT
        kw_model = KeyBERT()
    return kw_model

def extract_keywords(text, top_n=8):
    """Extracts keywords or key phrases from the given text"""
    if len(text.split()) < 30:
        return ["Insufficient text for keyword extraction."]
    if os.environ.get("ENABLE_HEAVY_MODELS") == "1":
        try:
            keywords = _get_keyword_model().extract_keywords(
                text,
                keyphrase_ngram_range=(1, 2),
                stop_words="english",
                top_n=top_n,
            )
            return [kw[0] for kw in keywords]
        except Exception as exc:
            print(f"[keyword_extractor] Failed to extract keywords: {exc}")

    stop_words = {
        "about", "after", "again", "also", "among", "been", "before", "being",
        "between", "both", "could", "each", "from", "have", "having", "into",
        "more", "most", "other", "over", "same", "such", "than", "that", "their",
        "there", "these", "they", "this", "those", "through", "under", "using",
        "very", "were", "what", "when", "where", "which", "while", "with", "would",
        "your", "the", "and", "for", "are", "was", "but", "not", "you", "all",
        "any", "can", "had", "her", "his", "its", "our", "out", "she", "has",
        "how", "man", "new", "now", "old", "see", "way", "who", "did", "get",
        "may", "one", "use", "the", "www", "also",
    }
    words = [
        word for word in re.findall(r"[a-z][a-z-]{2,}", text.lower())
        if word not in stop_words
    ]
    counts = Counter(words)
    if not counts:
        return ["Keywords unavailable."]
    return [word for word, _ in counts.most_common(top_n)]
