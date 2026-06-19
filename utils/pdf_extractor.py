import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file"""
    text = ""
    with fitz.open(pdf_path) as pdf:
        for page in pdf:
            text += page.get_text("text") + "\n"
    return text.strip()

def extract_title_and_abstract(text):
    """Simple heuristic to split title and abstract"""
    lines = text.split("\n")
    lines = [l.strip() for l in lines if l.strip()]
    
    # Assume first non-empty line = title
    title = lines[0] if lines else "Untitled"
    
    # Find 'Abstract' keyword
    abstract = ""
    for i, line in enumerate(lines):
        if "abstract" in line.lower():
            abstract = " ".join(lines[i+1 : i+10])  # next few lines
            break
    
    # fallback if no "abstract" keyword
    if not abstract and len(lines) > 2:
        abstract = " ".join(lines[1:6])
    
    return title, abstract
