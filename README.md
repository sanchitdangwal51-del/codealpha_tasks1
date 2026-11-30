# Graphic Era Hill University FAQ Chatbot

A responsive Graphic Era Hill University (GEHU) helpdesk chatbot built with Flask, NLTK, scikit-learn, TF-IDF, and cosine similarity. It includes 69 FAQs covering GEHU admissions and campuses, fees, courses, exams, attendance, results, the library, hostel, placements, scholarships, and college timings.

> **Please verify time-sensitive details:** The GEHU-specific admissions, campus, contact, and scholarship facts were checked against GEHU's public website and admissions portal on November 30, 2026. Fees, deadlines, eligibility, and policies can change; confirm them with GEHU before relying on or publishing them.

## Official GEHU sources

- [GEHU official website](https://gehu.ac.in/) — campus information and university contact details.
- [GEHU admissions portal](https://apply.gehu.ac.in/) — the current portal lists the 2027–28 intake, 70+ programmes across Dehradun, Bhimtal, and Haldwani, online applications, qualifying-exam merit admissions, and scholarship notices.
- [Dehradun academic fee structures](https://gehu.ac.in/dehradun/academic-fee-structures/), [scholarships](https://gehu.ac.in/dehradun/scholarships/), [academic calendar](https://gehu.ac.in/dehradun/academics/calendar/), and [placements](https://gehu.ac.in/dehradun/placements/).

The chatbot intentionally links to official sources for campus-specific and changing information rather than inventing fee amounts, deadlines, or policies.

## Project files

```text
chatbot/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Run in VS Code on Windows

1. Install Python 3.10 or newer. During installation, select **Add python.exe to PATH** if the installer offers it.
2. Open this project folder in VS Code and select **Terminal → New Terminal**.
3. Create a virtual environment. Use the command that works on your computer:

   ```powershell
   py -m venv .venv
   ```

   If `py` is not recognized but Python is installed in the standard per-user location, use:

   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
   ```

   Change `Python312` if your installed Python version uses a different folder name.

4. Install the project packages:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

5. Start the Flask app:

   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```

6. Open <http://127.0.0.1:5001> in your browser. Keep the terminal open while using the app. Press **Ctrl+C** in that terminal to stop it.

Run each command separately and wait for it to finish before entering the next one. If the virtual environment already exists, skip step 3. NLTK's tokenizer and stemmer used here do not require a separate NLTK data download.

## How the NLP matching works

1. **Preprocessing:** The `preprocess_text` function lowercases the question, tokenizes it with NLTK's `RegexpTokenizer`, removes common English stop words, and stems words with NLTK's `SnowballStemmer`. This normalizes related forms such as “registering” and “registered”.
2. **TF-IDF:** Scikit-learn's `TfidfVectorizer` turns the preprocessed FAQ questions and keywords into numeric vectors. It gives more weight to useful, distinctive terms and less weight to terms that appear in many FAQs.
3. **Cosine similarity:** The chatbot compares the user's question vector with each FAQ vector. The FAQ with the highest cosine similarity is returned when its score meets the matching threshold. Otherwise, the chatbot replies: “Sorry, I couldn't understand your question. Please ask something related to college.”

This is FAQ retrieval, not a generative AI model: answers come from the FAQ list in `app.py`.

## Chat API

`POST /api/chat` accepts a JSON request:

```json
{"question": "How do I apply to Graphic Era Hill University?"}
```

A successful request returns the answer, matched FAQ (or `null` for the fallback), and similarity confidence. Missing, empty, non-text, and overly long questions receive a clear `400` response.
