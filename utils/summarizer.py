import re

def generate_summary(text, max_len=130):
    """Summarize long research paper text."""
    if len(text.split()) < 50:
        return "Text too short for summarization."

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]
    summary_words = []
    for sentence in sentences:
        words = sentence.split()
        if len(summary_words) + len(words) > max_len:
            break
        summary_words.extend(words)
    if not summary_words:
        summary_words = text.split()[:max_len]
    return " ".join(summary_words)
