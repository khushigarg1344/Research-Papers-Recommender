from transformers import pipeline

def predict_subject(text):
    classifier = pipeline("zero-shot-classification",
                          model="facebook/bart-large-mnli")
    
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
    
    result = classifier(text, candidate_labels)
    return result["labels"][0]  # Most likely subject
