from flask import Flask, render_template, request, redirect, url_for, flash
import os
from utils.preprocess import clean_text
from utils.pdf_extractor import extract_text_from_pdf, extract_title_and_abstract
from utils.summarizer import generate_summary
from utils.keyword_extractor import extract_keywords
from models.subject_classifier import predict_subject
from models.paper_recommender import recommend_papers
from flask_mail import Mail, Message

app = Flask(__name__)
app.secret_key = "your_secret_key_here"

# Folder to store uploaded PDFs
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
# ------------------ ✉️ MAIL CONFIGURATION ------------------
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
app.config['MAIL_USERNAME'] = 'your_email@gmail.com'  # 🔹 Replace with your Gmail
app.config['MAIL_PASSWORD'] = 'your_app_password'     # 🔹 Use your Google App Password
app.config['MAIL_DEFAULT_SENDER'] = ('AI Scholar', 'your_email@gmail.com')

mail = Mail(app)

# ------------------ HOME PAGE ------------------
@app.route('/')
@app.route('/home')
def home():
    """Landing page with animations and Start button"""
    return render_template('home.html')

# ------------------ CONTACT FORM (POST) ------------------
@app.route('/contact', methods=['POST'])
def contact():
    """Send contact form message via email"""
    name = request.form.get('name')
    email = request.form.get('email')
    message_body = request.form.get('message')

    if not (name and email and message_body):
        flash("⚠️ Please fill out all fields before submitting.", "error")
        return redirect(url_for('home'))

    try:
        msg = Message(
            subject=f"New Contact Form Message from {name}",
            recipients=['your_email@gmail.com'],  # 🔹 The email where you want to receive messages
            body=f"Name: {name}\nEmail: {email}\n\nMessage:\n{message_body}"
        )
        mail.send(msg)
        flash("✅ Your message has been sent successfully!", "success")
    except Exception as e:
        print("Email Error:", e)
        flash("❌ Failed to send message. Please try again later.", "error")

    return redirect(url_for('home'))

# ------------------ MAIN UPLOAD PAGE ------------------
@app.route('/index', methods=['GET', 'POST'])
def index():
    """Upload a paper or enter details to get recommendations"""
    if request.method == 'POST':
        title, abstract = "", ""

        # Handle PDF Upload
        if 'pdf_file' in request.files:
            pdf = request.files['pdf_file']
            if pdf and pdf.filename.endswith('.pdf'):
                pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf.filename)
                pdf.save(pdf_path)
                text = extract_text_from_pdf(pdf_path)
                title, abstract = extract_title_and_abstract(text)
        else:
            text = ""

        # Manual input fallback
        if not title:
            title = request.form.get('title', '')
        if not abstract:
            abstract = request.form.get('abstract', '')

        # Preprocess text
        combined_text = clean_text(title + " " + abstract)

        # ---------------- AI MODULES ----------------
        subject = predict_subject(combined_text)
        summary = generate_summary(abstract)
        keywords = extract_keywords(abstract)
        recommendations = recommend_papers(combined_text)

        # Render results page
        return render_template(
            'result.html',
            title=title,
            abstract=abstract,
            subject=subject,
            summary=summary,
            keywords=keywords,
            recommendations=recommendations
        )

    # For GET request — show upload form
    return render_template('index.html')

# ------------------ RESULT PAGE ------------------
@app.route('/result')
def result():
    """Results page after AI processing"""
    return render_template('result.html')

# ------------------ RUN APP ------------------
if __name__ == '__main__':
    app.run(debug=True)
