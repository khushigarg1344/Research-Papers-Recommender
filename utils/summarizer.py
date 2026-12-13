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

    try:
        summary = _get_summarizer()(text, max_length=max_len, min_length=30, do_sample=False)
        return summary[0]['summary_text']
    except Exception as exc:
        print(f"[summarizer] Failed to generate summary: {exc}")
        return "Summary unavailable."
