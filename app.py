import os
import re
from flask import Flask, request, render_template, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
import pytesseract
from PIL import Image, ImageDraw
import spacy

# --- Configuration ---
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['STATIC_FOLDER'] = STATIC_FOLDER

# --- Load spaCy Model ---
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading 'en_core_web_sm' model...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# --- PII Regex Patterns (Your list) ---
PII_PATTERNS = {
    "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "PHONE": r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
    "SSN": r"\d{3}-\d{2}-\d{4}",
    "AADHAAR": r'\b[2-9]{1}\d{3}[-.\s]?\d{4}[-.\s]?\d{4}\b',
    "PAN": r'\b[A-Z]{5}\d{4}[A-Z]{1}\b',
    "CREDIT_CARD": r'\b(?:\d{4}[-.\s]?){3}\d{4}\b',
    "IBAN": r'\b[A-Z]{2}\d{2}[-.\s]?[A-Za-z0-9]{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}(?:[-.\s]?\d{4})?\b'
}

# --- Helper Function ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- YOUR PII REDACTION FUNCTION (The corrected version) ---
def redact_pii_in_image(image_path, output_path="redacted_image.png"):
    """
    Detects and redacts PII directly on an image using a more
    robust sequence-matching approach for spaCy entities.
    """
    try:
        img = Image.open(image_path)
        draw = ImageDraw.Draw(img)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DATAFRAME)

        data = data.dropna(subset=['text'])
        data = data[data.conf > 60]
        data['text'] = data['text'].astype(str)
        data['redacted'] = False

        # --- Phase 1: Regex ---
        print("--- Running Phase 1: Regex ---")
        for index, row in data.iterrows():
            if row['redacted']: continue
            word = row['text']
            for pii_type, pattern in PII_PATTERNS.items():
                if re.search(pattern, word):
                    x, y, w, h = row['left'], row['top'], row['width'], row['height']
                    draw.rectangle([(x, y), (x + w, y + h)], fill="black")
                    print(f"Redacted (Regex - {pii_type}): {word}")
                    data.loc[index, 'redacted'] = True
                    break 

        # --- Phase 2: spaCy ---
        print("\n--- Running Phase 2: spaCy (NER) ---")
        non_redacted_words = data[data['redacted'] == False]['text'].tolist()
        if not non_redacted_words:
            print("No text left for spaCy processing.")
            img.save(output_path)
            print(f"\nRedacted image saved to: {output_path}")
            return img

        full_text = " ".join(non_redacted_words)
        doc = nlp(full_text)
        sensitive_labels = ["PERSON", "GPE", "LOC", "DATE", "ORG"]
        
        spacy_pii_entities = {}
        for ent in doc.ents:
            if ent.label_ in sensitive_labels:
                spacy_pii_entities[ent.text] = ent.label_
        
        sorted_pii = sorted(spacy_pii_entities.items(), key=lambda x: len(x[0]), reverse=True)
        ocr_words = list(data[data['redacted'] == False].itertuples())
        num_ocr_words = len(ocr_words)

        for pii_text, pii_type in sorted_pii:
            pii_words = pii_text.lower().split()
            num_pii_words = len(pii_words)
            if num_pii_words == 0: continue

            for i in range(num_ocr_words - num_pii_words + 1):
                window_words = []
                original_indices = []
                is_already_redacted = False
                
                for j in range(num_pii_words):
                    ocr_word_tuple = ocr_words[i+j]
                    if data.loc[ocr_word_tuple.Index, 'redacted']:
                        is_already_redacted = True
                        break
                    window_words.append(ocr_word_tuple.text.lower())
                    original_indices.append(ocr_word_tuple.Index)
                
                if is_already_redacted: continue

                if window_words == pii_words:
                    print(f"Redacted (spaCy - {pii_type}): {pii_text}")
                    matched_rows = data.loc[original_indices]
                    min_x = matched_rows['left'].min()
                    min_y = matched_rows['top'].min()
                    max_x = (matched_rows['left'] + matched_rows['width']).max()
                    max_y = (matched_rows['top'] + matched_rows['height']).max()
                    draw.rectangle([(min_x, min_y), (max_x, max_y)], fill="black")
                    data.loc[original_indices, 'redacted'] = True

        img.save(output_path)
        print(f"\nRedacted image saved to: {output_path}")
        return img

    except Exception as e:
        print(f"An error occurred during image redaction: {e}")
        return None

# --- Flask Routes ---

@app.route('/')
def index():
    """Renders the main upload page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handles the file upload and processing."""
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        # Save the original file
        filename = secure_filename(file.filename)
        input_image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_image_path)
        
        # Define the output path
        redacted_filename = 'redacted_' + filename
        output_image_path = os.path.join(app.config['STATIC_FOLDER'], redacted_filename)
        
        # --- Process the Image ---
        redact_pii_in_image(input_image_path, output_image_path)
        
        # Pass the *URL* of the redacted image to the result page
        image_url = url_for('static', filename=redacted_filename)
        
        return render_template('result.html', image_url=image_url)
    
    return redirect(request.url)


# --- Main entry point ---
if __name__ == '__main__':
    # Create folders if they don't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(STATIC_FOLDER, exist_ok=True)
    # Run the app
    app.run(debug=True)