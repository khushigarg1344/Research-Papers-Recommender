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
    
    try:
        result = _get_classifier()(text, candidate_labels)
    except Exception as exc:
        print(f"[subject_classifier] Failed to classify subject: {exc}")
        return "Unclassified"
    return result["labels"][0]  # Most likely subject
