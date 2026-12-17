import re
from collections import Counter

def extract_keywords(text, top_n=8):
    """Extracts keywords or key phrases from the given text"""
    if len(text.split()) < 30:
        return ["Insufficient text for keyword extraction."]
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
