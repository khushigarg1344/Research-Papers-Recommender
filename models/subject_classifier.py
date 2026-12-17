import os
import re

classifier = None

def _get_classifier():
    global classifier
    if classifier is None:
        from transformers import pipeline
        classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
        )
    return classifier

def predict_subject(text):
    candidate_labels = [
        "Artificial Intelligence",
        "Machine Learning",
        "Natural Language Processing",
        "Computer Vision",
        "Data Mining",
        "Cyber Security",
        "Software Engineering",
        "Networking",
        "Mathematics",
        "Physics",
        "Biology"
    ]
    
    if os.environ.get("ENABLE_HEAVY_MODELS") == "1":
        try:
            result = _get_classifier()(text, candidate_labels)
            return result["labels"][0]
        except Exception as exc:
            print(f"[subject_classifier] Failed to classify subject: {exc}")

    text = re.sub(r"[^a-z0-9\s-]", " ", text.lower())
    keywords = {
        "Artificial Intelligence": {"artificial intelligence", " ai "},
        "Machine Learning": {"machine learning", "neural network", "deep learning", "training model"},
        "Natural Language Processing": {"natural language", "nlp", "text mining", "language model", "linguistic"},
        "Computer Vision": {"computer vision", "image recognition", "image processing", "object detection"},
        "Data Mining": {"data mining", "data analytics", "clustering", "dataset"},
        "Cyber Security": {"cyber security", "cybersecurity", "intrusion", "malware", "encryption"},
        "Software Engineering": {"software engineering", "software development", "programming", "code quality"},
        "Networking": {"network protocol", "wireless network", "internet traffic"},
        "Mathematics": {"mathematics", "theorem", "equation", "algebra", "calculus"},
        "Physics": {"physics", "quantum", "particle", "thermodynamics"},
        "Biology": {"biology", "biomedical", "gene", "protein", "cellular"},
    }

    padded_text = f" {text} "
    ranked = [
        (sum(padded_text.count(term) for term in terms), label)
        for label, terms in keywords.items()
    ]
    score, label = max(ranked, default=(0, ""))
    return label if score else "Unclassified"
