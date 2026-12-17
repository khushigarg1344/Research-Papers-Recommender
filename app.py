from flask import Flask, render_template, request, redirect, url_for, flash, session
import os
import tempfile
from utils.preprocess import clean_text
from utils.pdf_extractor import extract_text_from_pdf, extract_title_and_abstract
from utils.summarizer import generate_summary
from utils.keyword_extractor import extract_keywords
from models.subject_classifier import predict_subject
from models.paper_recommender import recommend_papers, search_papers
from models.db import (
    init_db,
    verify_user,
    create_user,
    get_user_by_id,
    add_history,
    get_history,
    get_recent_searches,
    add_bookmark,
    remove_bookmark,
    get_bookmarks,
    increment_paper_view,
    get_trending_papers,
    get_user_interests,
)
from flask_mail import Mail, Message
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'your_secret_key_here')
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024

# Folder to store uploaded PDFs
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ------------------ ✉️ MAIL CONFIGURATION ------------------
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', '')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_PASSWORD', '')
app.config['MAIL_DEFAULT_SENDER'] = (
    'AI Scholar',
    os.environ.get('MAIL_DEFAULT_SENDER', app.config['MAIL_USERNAME']),
)

mail = Mail(app)
init_db()


@app.route('/health')
def health():
    return {'status': 'ok'}, 200


def current_user():
    user_id = session.get('user_id')
    if not user_id:
        return None
    return get_user_by_id(user_id)


@app.route('/')
@app.route('/home')
def home():
    """Landing page with animations and trending papers."""
    return render_template('home.html', user=current_user(), trending=get_trending_papers())


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            flash('Please enter both username and password.', 'error')
            return redirect(url_for('login'))

        user = verify_user(username, password)
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Logged in successfully!', 'success')
            return redirect(url_for('dashboard'))

        flash('Invalid username or password.', 'error')
        return redirect(url_for('login'))

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        interests = request.form.get('interests', '').strip()

        if not username or not password:
            flash('Username and password are required.', 'error')
            return redirect(url_for('register'))

        user_id = create_user(username, password, interests)
        if not user_id:
            flash('Username already exists. Choose another.', 'error')
            return redirect(url_for('register'))

        flash('Your account has been created. Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('home'))


@app.route('/dashboard')
def dashboard():
    user = current_user()
    if not user:
        flash('Please log in to view your dashboard.', 'error')
        return redirect(url_for('login'))

    user_id = user['id']
    interests = get_user_interests(user_id)
    recommendations = []
    if interests:
        recommendations = recommend_papers(' '.join(interests), top_n=6, subject_bias=interests)

    return render_template(
        'dashboard.html',
        user=user,
        bookmarks=get_bookmarks(user_id),
        history=get_history(user_id),
        recent_searches=get_recent_searches(user_id),
        trending=get_trending_papers(),
        interests=interests,
        recommendations=recommendations,
    )


@app.route('/search', methods=['GET', 'POST'])
def search():
    user = current_user()
    results = []
    query_description = None

    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        author = request.form.get('author', '').strip()
        keywords = request.form.get('keywords', '').strip()
        field = request.form.get('field', '').strip()

        results = search_papers(title=title, author=author, keywords=keywords, field=field)
        query_description = ' / '.join(part for part in [title, author, keywords, field] if part)

        if user:
            add_history(user['id'], 'search', query_description)

        if not results:
            flash('No papers matched your search criteria. Try broader keywords.', 'info')

    return render_template('search.html', user=user, results=results, query_description=query_description)


@app.route('/bookmark', methods=['POST'])
def bookmark():
    user = current_user()
    if not user:
        flash('Please log in to save papers.', 'error')
        return redirect(url_for('login'))

    paper_link = request.form.get('paper_link', '').strip() or request.form.get('title', '').strip()
    title = request.form.get('title', '').strip() or 'Saved Research Paper'
    subject = request.form.get('subject', '').strip() or 'General'

    if not paper_link:
        flash('Unable to save this paper. Missing link or title.', 'error')
        return redirect(request.referrer or url_for('dashboard'))

    saved = add_bookmark(user['id'], paper_link, title=title, subject=subject)
    if saved:
        add_history(user['id'], 'bookmark', title, paper_link)
        increment_paper_view(paper_link, title=title, subject=subject)
        flash('Paper saved to your bookmarks.', 'success')
    else:
        flash('This paper is already in your bookmarks.', 'info')

    return redirect(request.referrer or url_for('dashboard'))


@app.route('/index', methods=['GET', 'POST'])
def index():
    """Upload a paper or enter details to get recommendations"""
    if request.method == 'POST':
        title, abstract = '', ''

        pdf = request.files.get('pdf_file')
        if pdf and pdf.filename:
            if not secure_filename(pdf.filename).lower().endswith('.pdf'):
                flash('Please upload a valid PDF file.', 'error')
                return redirect(url_for('index'))

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix='.pdf',
                    dir=app.config['UPLOAD_FOLDER'],
                    delete=False,
                ) as temp_file:
                    temp_path = temp_file.name
                pdf.save(temp_path)
                text = extract_text_from_pdf(temp_path)
                title, abstract = extract_title_and_abstract(text)
                if not text:
                    flash('No text could be extracted from this PDF. Try another file or enter the details manually.', 'error')
                    return redirect(url_for('index'))
            except Exception as exc:
                app.logger.warning('Failed to process uploaded PDF: %s', exc)
                flash('We could not read that PDF. Check that it is not damaged or password-protected, then try again.', 'error')
                return redirect(url_for('index'))
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        if not title:
            title = request.form.get('title', '')
        if not abstract:
            abstract = request.form.get('abstract', '')

        combined_text = clean_text(title + ' ' + abstract)
        subject = predict_subject(combined_text)
        summary = generate_summary(abstract)
        keywords = extract_keywords(abstract)
        recommendations = recommend_papers(combined_text, subject_bias=get_user_interests(session.get('user_id')) if current_user() else None)

        if current_user():
            add_history(current_user()['id'], 'recommendation', title or abstract[:80])

        bookmark_link = f'uploaded://{title[:120]}' if title else ''

        return render_template(
            'result.html',
            user=current_user(),
            title=title,
            abstract=abstract,
            subject=subject,
            summary=summary,
            keywords=keywords,
            recommendations=recommendations,
            bookmark_link=bookmark_link,
        )

    return render_template('index.html', user=current_user())


@app.errorhandler(413)
def request_entity_too_large(_error):
    flash('The PDF is too large. Please upload a file smaller than 20 MB.', 'error')
    return redirect(url_for('index'))


@app.route('/result')
def result():
    """Results page after AI processing"""
    return render_template('result.html', user=current_user())


if __name__ == '__main__':
    app.run(debug=True)
