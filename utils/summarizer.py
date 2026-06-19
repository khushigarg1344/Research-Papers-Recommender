from transformers import pipeline

# Load once globally for performance
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def generate_summary(text, max_len=130):
    """Summarize long research paper text."""
    if len(text.split()) < 50:
        return "Text too short for summarization."

    summary = summarizer(text, max_length=max_len, min_length=30, do_sample=False)
    return summary[0]['summary_text']
