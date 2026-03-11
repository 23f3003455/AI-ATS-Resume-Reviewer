# AI Resume Reviewer

An AI-powered resume analysis tool that evaluates resumes for **ATS compatibility, grammar quality, keyword optimization, and job description alignment**. It provides actionable suggestions that can be directly copied into a resume.

The application is implemented as a **FastAPI backend serving an interactive frontend** in a single deployment. It analyzes uploaded PDF or DOCX resumes and produces detailed feedback to improve job application success. 

---

## Features

### ATS Resume Scoring

Analyzes resume structure and generates an **ATS compatibility score (0–100)** based on:

* Section detection (Education, Experience, Skills, etc.)
* Keyword density
* Readability level
* Resume formatting
* Action verbs usage

### Resume Grammar & Style Analysis

Detects:

* Grammar issues
* Spelling mistakes
* Weak action verbs
* Passive voice

Provides **clear suggestions with improved sentence snippets**.

### Keyword & Skill Extraction

Uses NLP models to extract:

* Technical skills
* Important keywords
* Named entities (organizations, tools, technologies)

Helps optimize resumes for ATS keyword matching.

### Job Description Matching

Compares the resume against a job description and calculates a **semantic match percentage**.

Also identifies:

* Missing keywords
* Matched keywords
* Recommendations to improve alignment.

### AI Sentence Improvements

Identifies weak sentences and suggests stronger rewritten alternatives using a **T5 paraphrasing model**.

### Modern UI

The application includes a responsive frontend with:

* Drag & drop resume upload
* ATS score visualization
* Resume improvement suggestions
* Keyword highlighting
* Job description match analysis

---

## Tech Stack

Backend

* FastAPI
* Python
* SentenceTransformers
* spaCy
* KeyBERT
* LanguageTool
* HuggingFace Transformers

Frontend

* HTML
* CSS
* Vanilla JavaScript

Machine Learning / NLP

* SentenceTransformers (semantic similarity)
* spaCy (NLP processing)
* KeyBERT (keyword extraction)
* T5 model (sentence paraphrasing)

Resume Parsing

* PyMuPDF (PDF parsing)
* python-docx (DOCX parsing)

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/ai-resume-reviewer.git
cd ai-resume-reviewer
```

Install dependencies

```bash
pip install fastapi uvicorn python-multipart PyMuPDF python-docx language-tool-python spacy keybert sentence-transformers transformers torch
```

Download spaCy model

```bash
python -m spacy download en_core_web_sm
```

---

## Running the Application

Start the server

```bash
uvicorn app:app --reload
```

Open in browser

```
http://127.0.0.1:8000
```

Upload a resume and start analyzing.

---

## How It Works

1. User uploads a resume (PDF or DOCX).
2. The system extracts text from the document.
3. NLP models analyze:

   * Grammar
   * Keywords
   * Resume structure
4. ATS scoring algorithm evaluates the resume.
5. If a job description is provided, semantic matching is performed.
6. The UI displays:

   * ATS score
   * Improvement suggestions
   * Keyword insights
   * Sentence improvements.

---

## Example Output

The system returns structured analysis including:

* ATS Score (with grading)
* Resume improvement suggestions
* Grammar issues
* Keyword analysis
* Job description match percentage
* Sentence rewriting suggestions

---
