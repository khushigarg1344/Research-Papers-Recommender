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
        return ["Keyword extraction unavailable."]
