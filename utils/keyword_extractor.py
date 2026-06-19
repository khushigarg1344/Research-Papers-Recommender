from keybert import KeyBERT

kw_model = KeyBERT()

def extract_keywords(text, top_n=8):
    """Extracts keywords or key phrases from the given text"""
    if len(text.split()) < 30:
        return ["Insufficient text for keyword extraction."]
    keywords = kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 2), stop_words='english', top_n=top_n)
    return [kw[0] for kw in keywords]
