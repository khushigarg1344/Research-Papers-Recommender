import os
import re

summarizer = None

def _get_summarizer():
    global summarizer
    if summarizer is None:
        from transformers import pipeline
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return summarizer

def generate_summary(text, max_len=130):
    """Summarize long research paper text."""
    if len(text.split()) < 50:
        return "Text too short for summarization."

    if os.environ.get("ENABLE_HEAVY_MODELS") == "1":
        try:
            summary = _get_summarizer()(text, max_length=max_len, min_length=30, do_sample=False)
            return summary[0]["summary_text"]
        except Exception as exc:
            print(f"[summarizer] Failed to generate summary: {exc}")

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
