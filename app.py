"""
AI Resume Reviewer — Single-File Full-Stack Application
========================================================
FastAPI backend serving an HTML frontend for resume analysis.

Features:
  1. Resume Upload (PDF / DOCX)
  2. Resume Parsing (PyMuPDF / python-docx)
  3. Grammar & Spelling Check (language_tool_python)
  4. Keyword Extraction (spaCy + KeyBERT)
  5. ATS Compatibility Score (custom algorithm)
  6. Job Description Matching (SentenceTransformers)
  7. Paraphrasing Suggestions (HuggingFace T5)
  8. Frontend served directly from FastAPI

To Run:
    pip install fastapi uvicorn python-multipart PyMuPDF python-docx language-tool-python spacy keybert sentence-transformers transformers torch
    python -m spacy download en_core_web_sm
    uvicorn app:app --reload

To Uninstall:
    pip uninstall -y fastapi uvicorn python-multipart PyMuPDF python-docx language-tool-python spacy keybert sentence-transformers transformers torch
    python -m pip uninstall -y en-core-web-sm

"""

from __future__ import annotations

import io
import re
import math
import logging
import textwrap
from collections import Counter
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse

# ---------------------------------------------------------------------------
# Lazy-loaded heavy libraries (imported on first use to speed up startup)
# ---------------------------------------------------------------------------
_spacy_nlp = None
_kw_model = None
_st_model = None
_t5_tokenizer = None
_t5_model = None
_lang_tool = None


def get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        import spacy
        try:
            _spacy_nlp = spacy.load("en_core_web_sm")
        except OSError:
            import subprocess, sys
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            _spacy_nlp = spacy.load("en_core_web_sm")
    return _spacy_nlp


def get_keybert():
    global _kw_model
    if _kw_model is None:
        from keybert import KeyBERT
        _kw_model = KeyBERT()
    return _kw_model


def get_sentence_transformer():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _st_model


def get_t5():
    global _t5_tokenizer, _t5_model
    if _t5_model is None:
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        model_name = "Vamsi/T5_Paraphrase_Paws"
        _t5_tokenizer = T5Tokenizer.from_pretrained(model_name)
        _t5_model = T5ForConditionalGeneration.from_pretrained(model_name)
    return _t5_tokenizer, _t5_model


def get_language_tool():
    global _lang_tool
    if _lang_tool is None:
        import language_tool_python
        _lang_tool = language_tool_python.LanguageTool("en-US")
    return _lang_tool


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="AI Resume Reviewer")
logger = logging.getLogger("resume_reviewer")

# ---------------------------------------------------------------------------
# Resume parsing helpers
# ---------------------------------------------------------------------------

def parse_pdf(data: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF."""
    import fitz  # PyMuPDF
    text_parts: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def parse_docx(data: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    from docx import Document
    doc = Document(io.BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs)


# ---------------------------------------------------------------------------
# Grammar & Spelling
# ---------------------------------------------------------------------------

def check_grammar(text: str) -> list[dict]:
    """Return grammar / spelling issues via LanguageTool."""
    try:
        tool = get_language_tool()
        matches = tool.check(text)
        issues: list[dict] = []
        for m in matches[:30]:  # cap to 30
            issues.append({
                "message": m.message,
                "context": m.context,
                "suggestions": m.replacements[:3],
                "category": m.category,
                "offset": m.offset,
                "length": m.errorLength,
            })
        return issues
    except Exception as exc:
        logger.warning("LanguageTool unavailable: %s — using fallback", exc)
        return _fallback_grammar_check(text)


def _fallback_grammar_check(text: str) -> list[dict]:
    """Lightweight regex-based grammar/spelling heuristics."""
    issues: list[dict] = []
    # Common misspellings
    misspellings = {
        "recieve": "receive", "occured": "occurred", "seperate": "separate",
        "definately": "definitely", "accomodate": "accommodate",
        "managment": "management", "enviroment": "environment",
        "developement": "development", "responsibilites": "responsibilities",
        "acheive": "achieve", "beleive": "believe", "calender": "calendar",
        "collegue": "colleague", "comittee": "committee", "concensus": "consensus",
        "entreprenur": "entrepreneur", "goverment": "government",
        "immediatly": "immediately", "independant": "independent",
        "knowlege": "knowledge", "liason": "liaison", "maintainance": "maintenance",
        "neccessary": "necessary", "occassion": "occasion", "proffesional": "professional",
        "recomend": "recommend", "refered": "referred", "succesful": "successful",
        "thier": "their", "untill": "until", "wierd": "weird",
    }
    lower_text = text.lower()
    for wrong, right in misspellings.items():
        if wrong in lower_text:
            idx = lower_text.index(wrong)
            ctx_start = max(0, idx - 20)
            ctx_end = min(len(text), idx + len(wrong) + 20)
            issues.append({
                "message": f"Possible misspelling: '{wrong}' → '{right}'",
                "context": text[ctx_start:ctx_end],
                "suggestions": [right],
                "category": "SPELLING",
                "offset": idx,
                "length": len(wrong),
            })

    # Repeated words
    for m in re.finditer(r"\b(\w+)\s+\1\b", text, re.IGNORECASE):
        issues.append({
            "message": f"Repeated word: '{m.group(1)}'",
            "context": text[max(0, m.start() - 15):m.end() + 15],
            "suggestions": [m.group(1)],
            "category": "DUPLICATION",
            "offset": m.start(),
            "length": len(m.group(0)),
        })

    # Passive voice patterns
    passive_re = re.compile(
        r"\b(was|were|been|being|is|are|am)\s+(being\s+)?"
        r"(given|taken|made|done|said|gone|known|seen|told|found|thought|"
        r"used|called|asked|needed|felt|become|left|put|meant|kept|let|"
        r"begun|shown|heard|played|run|moved|lived|believed|brought|happened|"
        r"written|provided|sat|stood|lost|paid|met|included|continued|set|"
        r"learned|changed|led|understood|watched|followed|created|developed|"
        r"managed|handled|organized|coordinated|implemented|executed|delivered|"
        r"achieved|completed|performed|conducted|maintained|supported|assisted)\b",
        re.IGNORECASE,
    )
    for m in passive_re.finditer(text):
        ctx_start = max(0, m.start() - 20)
        ctx_end = min(len(text), m.end() + 30)
        issues.append({
            "message": "Consider using active voice for stronger impact.",
            "context": text[ctx_start:ctx_end],
            "suggestions": ["Rewrite using active voice"],
            "category": "STYLE",
            "offset": m.start(),
            "length": len(m.group(0)),
        })

    # Weak action verbs
    weak_verbs = ["helped", "assisted", "worked on", "was responsible for",
                  "participated in", "was involved in", "handled"]
    for verb in weak_verbs:
        idx = lower_text.find(verb)
        if idx != -1:
            ctx_start = max(0, idx - 20)
            ctx_end = min(len(text), idx + len(verb) + 30)
            issues.append({
                "message": f"Weak action verb '{verb}' — use a stronger verb.",
                "context": text[ctx_start:ctx_end],
                "suggestions": ["led", "spearheaded", "drove", "engineered", "orchestrated"],
                "category": "RESUME_STYLE",
                "offset": idx,
                "length": len(verb),
            })

    return issues[:30]


# ---------------------------------------------------------------------------
# Keyword Extraction
# ---------------------------------------------------------------------------

# Curated industry skill/keyword bank
SKILL_BANK: set[str] = {
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go", "rust",
    "swift", "kotlin", "php", "scala", "r", "matlab", "sql", "nosql", "html", "css",
    "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi",
    "spring", "rails", ".net", "tensorflow", "pytorch", "keras", "scikit-learn",
    "pandas", "numpy", "matplotlib", "docker", "kubernetes", "aws", "azure", "gcp",
    "terraform", "ansible", "jenkins", "ci/cd", "git", "github", "gitlab",
    "machine learning", "deep learning", "natural language processing", "nlp",
    "computer vision", "data science", "data analysis", "data engineering",
    "database", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "rest api", "graphql", "microservices", "agile", "scrum", "kanban",
    "project management", "team leadership", "communication", "problem solving",
    "critical thinking", "time management", "leadership", "collaboration",
    "strategic planning", "budgeting", "stakeholder management",
    "powerpoint", "excel", "tableau", "power bi", "jira", "confluence",
    "figma", "sketch", "adobe", "photoshop", "illustrator",
    "cybersecurity", "penetration testing", "networking", "linux", "windows",
    "devops", "sre", "blockchain", "cloud computing", "saas", "etl",
    "spark", "hadoop", "kafka", "airflow", "snowflake", "databricks",
}


def extract_keywords(text: str) -> dict:
    """Extract keywords via spaCy NER + KeyBERT + skill bank matching."""
    results: dict = {"keybert": [], "entities": [], "skills_found": []}

    # --- KeyBERT ---
    try:
        kw = get_keybert()
        kw_results = kw.extract_keywords(
            text, keyphrase_ngram_range=(1, 2), stop_words="english",
            top_n=15, use_mmr=True, diversity=0.5,
        )
        results["keybert"] = [{"keyword": k, "score": round(s, 3)} for k, s in kw_results]
    except Exception as exc:
        logger.warning("KeyBERT unavailable: %s — using TF fallback", exc)
        results["keybert"] = _fallback_keyword_extraction(text)

    # --- spaCy NER ---
    try:
        nlp = get_spacy()
        doc = nlp(text[:100_000])  # cap length
        ent_counter: Counter = Counter()
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PRODUCT", "GPE", "WORK_OF_ART", "EVENT", "LAW",
                               "PERSON", "DATE", "CARDINAL", "LANGUAGE"):
                ent_counter[(ent.text.strip(), ent.label_)] += 1
        results["entities"] = [
            {"text": t, "label": l, "count": c}
            for (t, l), c in ent_counter.most_common(20)
        ]
    except Exception as exc:
        logger.warning("spaCy unavailable: %s", exc)

    # --- Skill bank matching ---
    lower = text.lower()
    found_skills = sorted(s for s in SKILL_BANK if s in lower)
    results["skills_found"] = found_skills

    return results


def _fallback_keyword_extraction(text: str) -> list[dict]:
    """Simple TF-based keyword extraction when KeyBERT is unavailable."""
    stop = {"the","a","an","and","or","but","in","on","at","to","for","of","with",
            "by","from","is","was","were","are","been","be","have","has","had",
            "do","does","did","will","would","could","should","may","might",
            "shall","can","this","that","these","those","i","you","he","she",
            "it","we","they","me","him","her","us","them","my","your","his",
            "its","our","their","what","which","who","whom","where","when",
            "how","not","no","nor","as","if","then","so","than","too","very",
            "just","about","also","into","over","after","before","between",
            "through","during","above","below","up","down","out","off","all",
            "each","every","both","few","more","most","other","some","such",
            "only","own","same","new","old","many","much","well","back","even",
            "still","here","there","any","work","worked","working","used","using"}
    words = re.findall(r"[a-z]{3,}", text.lower())
    counts = Counter(w for w in words if w not in stop)
    total = sum(counts.values()) or 1
    top = counts.most_common(15)
    return [{"keyword": w, "score": round(c / total, 3)} for w, c in top]


# ---------------------------------------------------------------------------
# ATS Compatibility Score
# ---------------------------------------------------------------------------

SECTION_PATTERNS: dict[str, re.Pattern] = {
    "contact":    re.compile(r"(email|phone|address|linkedin|github|portfolio|contact)", re.I),
    "summary":    re.compile(r"(summary|objective|profile|about\s*me|professional\s*summary)", re.I),
    "experience": re.compile(r"(experience|employment|work\s*history|professional\s*experience)", re.I),
    "education":  re.compile(r"(education|academic|degree|university|college|school)", re.I),
    "skills":     re.compile(r"(skills|technical\s*skills|competencies|expertise|proficiency)", re.I),
    "projects":   re.compile(r"(projects|personal\s*projects|portfolio)", re.I),
    "certifications": re.compile(r"(certifications?|licenses?|accreditations?)", re.I),
}


def _flesch_kincaid_grade(text: str) -> float:
    """Approximate Flesch–Kincaid grade level."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 3]
    words = re.findall(r"[a-zA-Z]+", text)
    if not sentences or not words:
        return 0.0
    syllable_count = sum(_count_syllables(w) for w in words)
    avg_sent_len = len(words) / len(sentences)
    avg_syl = syllable_count / len(words)
    return 0.39 * avg_sent_len + 11.8 * avg_syl - 15.59


def _count_syllables(word: str) -> int:
    word = word.lower().rstrip("e")
    count = len(re.findall(r"[aeiouy]+", word))
    return max(count, 1)


def compute_ats_score(text: str, keywords_data: dict) -> dict:
    """Compute ATS compatibility score 0–100 with breakdown."""
    scores: dict[str, dict] = {}
    suggestions: list[str] = []

    # 1. Section detection (30 points)
    essential = ["contact", "experience", "education", "skills"]
    nice_to_have = ["summary", "projects", "certifications"]
    found_sections = {name for name, pat in SECTION_PATTERNS.items() if pat.search(text)}

    essential_found = found_sections & set(essential)
    nice_found = found_sections & set(nice_to_have)
    section_score = (len(essential_found) / len(essential)) * 22 + (len(nice_found) / len(nice_to_have)) * 8
    section_score = min(30, section_score)
    scores["sections"] = {"score": round(section_score, 1), "max": 30,
                          "found": sorted(found_sections),
                          "missing": sorted(set(essential) - essential_found)}
    for m in sorted(set(essential) - essential_found):
        suggestions.append(f"Add a clearly labeled '{m.title()}' section.")
    if "summary" not in found_sections:
        suggestions.append("Consider adding a professional Summary/Objective section.")

    # 2. Keyword density (25 points)
    skills_found = keywords_data.get("skills_found", [])
    skill_count = len(skills_found)
    kw_score = min(25, (skill_count / 8) * 25)  # 8 skills → full marks
    scores["keywords"] = {"score": round(kw_score, 1), "max": 25,
                          "count": skill_count, "skills": skills_found[:15]}
    if skill_count < 5:
        suggestions.append("Include more industry-relevant keywords and technical skills.")

    # 3. Readability (20 points)
    grade = _flesch_kincaid_grade(text)
    # Ideal: grade 8-12
    if 8 <= grade <= 12:
        read_score = 20
    elif 6 <= grade < 8 or 12 < grade <= 14:
        read_score = 15
    else:
        read_score = max(5, 20 - abs(grade - 10) * 2)
    read_score = min(20, max(0, read_score))
    scores["readability"] = {"score": round(read_score, 1), "max": 20,
                             "grade_level": round(grade, 1)}
    if grade > 14:
        suggestions.append("Simplify language — your resume reads at a very high grade level.")
    elif grade < 6:
        suggestions.append("Add more detail and use professional terminology.")

    # 4. Formatting & length (15 points)
    word_count = len(text.split())
    lines = text.split("\n")
    fmt_score = 15.0

    if word_count < 150:
        fmt_score -= 5
        suggestions.append("Resume is very short. Aim for 400–800 words for a strong one-page resume.")
    elif word_count > 1200:
        fmt_score -= 3
        suggestions.append("Resume may be too long. Consider condensing to 1–2 pages.")

    # Check for bullet-style indicators
    bullet_lines = sum(1 for l in lines if re.match(r"^\s*[•\-\*▪►➤➢]", l))
    if bullet_lines < 3 and word_count > 200:
        fmt_score -= 3
        suggestions.append("Use bullet points to make achievements scannable by ATS systems.")

    # Check for quantified achievements
    quant_pattern = re.compile(r"\d+%|\$[\d,]+|\d+\+?\s*(years?|clients?|projects?|team|members?|users?)", re.I)
    quant_matches = quant_pattern.findall(text)
    if len(quant_matches) < 2:
        fmt_score -= 2
        suggestions.append("Add quantified achievements (percentages, dollar amounts, team sizes).")

    fmt_score = max(0, fmt_score)
    scores["formatting"] = {"score": round(fmt_score, 1), "max": 15,
                            "word_count": word_count, "bullet_points": bullet_lines,
                            "quantified_achievements": len(quant_matches)}

    # 5. Action verbs (10 points)
    strong_verbs = {"achieved", "led", "managed", "developed", "created", "designed",
                    "implemented", "increased", "decreased", "improved", "launched",
                    "built", "delivered", "drove", "established", "generated",
                    "negotiated", "optimized", "orchestrated", "pioneered",
                    "reduced", "resolved", "revamped", "spearheaded", "streamlined",
                    "transformed", "architected", "automated", "consolidated",
                    "engineered", "executed", "facilitated", "mentored", "scaled"}
    lower = text.lower()
    found_verbs = [v for v in strong_verbs if v in lower]
    verb_score = min(10, (len(found_verbs) / 5) * 10)
    scores["action_verbs"] = {"score": round(verb_score, 1), "max": 10,
                              "found": sorted(found_verbs)}
    if len(found_verbs) < 3:
        suggestions.append("Start bullet points with strong action verbs (led, built, optimized, etc.).")

    total = sum(v["score"] for v in scores.values())
    total = min(100, max(0, total))

    return {
        "total_score": round(total),
        "breakdown": scores,
        "suggestions": suggestions,
        "grade": _score_to_grade(total),
    }


def _score_to_grade(score: float) -> str:
    if score >= 90: return "A+"
    if score >= 80: return "A"
    if score >= 70: return "B+"
    if score >= 60: return "B"
    if score >= 50: return "C"
    if score >= 40: return "D"
    return "F"


# ---------------------------------------------------------------------------
# Job Description Matching
# ---------------------------------------------------------------------------

def match_job_description(resume_text: str, jd_text: str) -> dict:
    """Compute semantic similarity between resume and JD."""
    if not jd_text or not jd_text.strip():
        return {"match_pct": None, "message": "No job description provided."}

    try:
        model = get_sentence_transformer()
        embeddings = model.encode([resume_text[:5000], jd_text[:5000]])
        from numpy import dot
        from numpy.linalg import norm
        cos_sim = float(dot(embeddings[0], embeddings[1]) / (norm(embeddings[0]) * norm(embeddings[1])))
        pct = round(max(0, min(100, cos_sim * 100)), 1)
    except Exception as exc:
        logger.warning("SentenceTransformers unavailable: %s — using fallback", exc)
        pct = _fallback_similarity(resume_text, jd_text)

    # Keyword gap analysis
    jd_lower = jd_text.lower()
    resume_lower = resume_text.lower()
    jd_skills = sorted(s for s in SKILL_BANK if s in jd_lower)
    resume_skills = sorted(s for s in SKILL_BANK if s in resume_lower)
    missing = sorted(set(jd_skills) - set(resume_skills))
    matched = sorted(set(jd_skills) & set(resume_skills))

    return {
        "match_pct": pct,
        "jd_keywords": jd_skills,
        "resume_keywords": resume_skills,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "recommendation": _match_recommendation(pct),
    }


def _fallback_similarity(text_a: str, text_b: str) -> float:
    """Jaccard-based similarity when SentenceTransformers is unavailable."""
    stop = {"the","a","an","and","or","but","in","on","at","to","for","of","with",
            "by","from","is","was","were","are","been","be","have","has","had",
            "this","that","i","you","we","they","it","my","your","our","their"}
    words_a = set(re.findall(r"[a-z]{3,}", text_a.lower())) - stop
    words_b = set(re.findall(r"[a-z]{3,}", text_b.lower())) - stop
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return round((len(intersection) / len(union)) * 100, 1)


def _match_recommendation(pct: float) -> str:
    if pct >= 80:
        return "Excellent match! Your resume aligns strongly with this job description."
    if pct >= 60:
        return "Good match. Consider adding a few missing keywords to strengthen alignment."
    if pct >= 40:
        return "Moderate match. Tailor your resume more closely to this specific role."
    return "Low match. Significantly customize your resume for this position."


# ---------------------------------------------------------------------------
# Paraphrasing Suggestions
# ---------------------------------------------------------------------------

def paraphrase_sentences(text: str) -> list[dict]:
    """Identify weak sentences and suggest paraphrased alternatives."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]

    # Filter for "weak" sentences — those with passive voice, weak verbs, or vague language
    weak_indicators = re.compile(
        r"\b(responsible for|helped|assisted|worked on|was involved|participated|"
        r"was responsible|duties included|tasked with|in charge of)\b", re.I,
    )
    weak_sentences = [s for s in sentences if weak_indicators.search(s)][:5]

    if not weak_sentences:
        # Pick a few random sentences to improve anyway
        weak_sentences = [s for s in sentences if 20 < len(s) < 200][:3]

    results: list[dict] = []
    try:
        tokenizer, model = get_t5()
        for sent in weak_sentences:
            input_text = f"paraphrase: {sent} </s>"
            encoding = tokenizer.encode_plus(
                input_text, max_length=256, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            outputs = model.generate(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
                max_length=256, num_beams=5, num_return_sequences=2,
                early_stopping=True,
            )
            paraphrases = []
            for out in outputs:
                decoded = tokenizer.decode(out, skip_special_tokens=True)
                if decoded.lower().strip() != sent.lower().strip():
                    paraphrases.append(decoded)
            results.append({"original": sent, "suggestions": paraphrases[:2]})
    except Exception as exc:
        logger.warning("T5 paraphraser unavailable: %s — using rule-based fallback", exc)
        results = _fallback_paraphrase(weak_sentences)

    return results


def _fallback_paraphrase(sentences: list[str]) -> list[dict]:
    """Rule-based paraphrasing for when the T5 model is unavailable."""
    replacements = [
        (r"\bresponsible for\b", "led"),
        (r"\bhelped\b", "contributed to"),
        (r"\bassisted in\b", "supported"),
        (r"\bworked on\b", "developed"),
        (r"\bwas involved in\b", "played a key role in"),
        (r"\bparticipated in\b", "contributed to"),
        (r"\bduties included\b", "key contributions included"),
        (r"\btasked with\b", "drove"),
        (r"\bin charge of\b", "managed"),
        (r"\bwas responsible for\b", "spearheaded"),
    ]
    results: list[dict] = []
    for sent in sentences:
        improved = sent
        for pattern, replacement in replacements:
            improved = re.sub(pattern, replacement, improved, flags=re.I)
        suggestions = []
        if improved != sent:
            suggestions.append(improved)
        # Second variant with different replacements
        variant = sent
        alt_replacements = [
            (r"\bresponsible for\b", "spearheaded"),
            (r"\bhelped\b", "drove"),
            (r"\bassisted in\b", "facilitated"),
            (r"\bworked on\b", "engineered"),
            (r"\bwas involved in\b", "orchestrated"),
            (r"\bparticipated in\b", "actively drove"),
            (r"\bduties included\b", "accomplishments featured"),
            (r"\btasked with\b", "owned"),
            (r"\bin charge of\b", "directed"),
            (r"\bwas responsible for\b", "owned and executed"),
        ]
        for pattern, replacement in alt_replacements:
            variant = re.sub(pattern, replacement, variant, flags=re.I)
        if variant != sent and variant != improved:
            suggestions.append(variant)
        results.append({"original": sent, "suggestions": suggestions})
    return results


# ---------------------------------------------------------------------------
# Main analysis endpoint
# ---------------------------------------------------------------------------

@app.post("/analyze")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(""),
):
    """Analyze an uploaded resume and return comprehensive feedback."""
    content = await resume.read()
    filename = resume.filename or ""

    # 1. Parse
    if filename.lower().endswith(".pdf"):
        text = parse_pdf(content)
    elif filename.lower().endswith(".docx"):
        text = parse_docx(content)
    else:
        return JSONResponse({"error": "Unsupported file type. Please upload a PDF or DOCX file."}, status_code=400)

    if not text or len(text.strip()) < 50:
        return JSONResponse({"error": "Could not extract sufficient text from the uploaded file."}, status_code=400)

    # 2. Grammar check
    grammar_issues = check_grammar(text)

    # 3. Keywords
    keywords_data = extract_keywords(text)

    # 4. ATS score
    ats = compute_ats_score(text, keywords_data)

    # 5. Job description matching
    jd_match = match_job_description(text, job_description)

    # 6. Paraphrasing
    paraphrases = paraphrase_sentences(text)

    return JSONResponse({
        "ats": ats,
        "grammar": grammar_issues,
        "keywords": keywords_data,
        "jd_match": jd_match,
        "paraphrases": paraphrases,
        "word_count": len(text.split()),
        "char_count": len(text),
    })


# ---------------------------------------------------------------------------
# Frontend — served as a single HTML page
# ---------------------------------------------------------------------------

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Resume Reviewer — AI-Powered Analysis</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0c0c0f;
    --surface: #141419;
    --surface-2: #1c1c24;
    --surface-3: #24242e;
    --border: #2a2a36;
    --border-focus: #4a5eff;
    --text: #e8e8ed;
    --text-dim: #8888a0;
    --text-muted: #5c5c72;
    --accent: #4a5eff;
    --accent-glow: rgba(74, 94, 255, 0.15);
    --green: #34d399;
    --green-dim: rgba(52, 211, 153, 0.12);
    --amber: #fbbf24;
    --amber-dim: rgba(251, 191, 36, 0.12);
    --red: #f87171;
    --red-dim: rgba(248, 113, 113, 0.12);
    --cyan: #22d3ee;
    --radius: 10px;
    --radius-sm: 6px;
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: 'IBM Plex Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    min-height: 100vh;
  }

  /* --- Top bar --- */
  .topbar {
    position: sticky; top: 0; z-index: 100;
    backdrop-filter: blur(16px);
    background: rgba(12, 12, 15, 0.8);
    border-bottom: 1px solid var(--border);
    padding: 0 2rem;
    height: 56px;
    display: flex; align-items: center; gap: 12px;
  }
  .topbar .logo {
    width: 28px; height: 28px;
    background: var(--accent);
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 14px; color: #fff;
  }
  .topbar h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.15rem; font-weight: 400; letter-spacing: -0.01em;
  }
  .topbar .badge {
    font-size: 0.65rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--accent);
    background: var(--accent-glow);
    padding: 3px 8px; border-radius: 4px; margin-left: 4px;
  }

  /* --- Layout --- */
  .container {
    max-width: 1120px; margin: 0 auto;
    padding: 2.5rem 2rem 4rem;
  }

  /* --- Upload area --- */
  .upload-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem;
    margin-bottom: 1.5rem;
  }
  @media (max-width: 720px) { .upload-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
  }
  .card-label {
    font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--text-muted); margin-bottom: 0.75rem;
  }

  .drop-zone {
    border: 2px dashed var(--border);
    border-radius: var(--radius);
    padding: 2.5rem 1.5rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
  }
  .drop-zone:hover, .drop-zone.drag-over {
    border-color: var(--accent);
    background: var(--accent-glow);
  }
  .drop-zone input { display: none; }
  .drop-zone .icon { font-size: 2rem; margin-bottom: 0.5rem; opacity: 0.5; }
  .drop-zone .label { font-size: 0.85rem; color: var(--text-dim); }
  .drop-zone .label strong { color: var(--accent); }
  .drop-zone .file-name {
    margin-top: 0.5rem; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem; color: var(--green);
  }

  textarea {
    width: 100%; min-height: 160px; resize: vertical;
    background: var(--surface-2); color: var(--text);
    border: 1px solid var(--border); border-radius: var(--radius-sm);
    padding: 0.85rem 1rem; font-family: inherit; font-size: 0.85rem;
    line-height: 1.6; transition: border-color 0.2s;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  textarea::placeholder { color: var(--text-muted); }

  /* --- Analyze button --- */
  .action-row { text-align: center; margin-bottom: 2rem; }
  .btn-analyze {
    display: inline-flex; align-items: center; gap: 8px;
    background: var(--accent); color: #fff; border: none;
    padding: 0.75rem 2.5rem; border-radius: 8px;
    font-family: inherit; font-size: 0.9rem; font-weight: 600;
    cursor: pointer; transition: transform 0.15s, box-shadow 0.15s;
    box-shadow: 0 0 0 0 var(--accent-glow);
  }
  .btn-analyze:hover { transform: translateY(-1px); box-shadow: 0 4px 24px var(--accent-glow); }
  .btn-analyze:disabled { opacity: 0.5; cursor: not-allowed; transform: none; box-shadow: none; }
  .btn-analyze .spinner {
    width: 16px; height: 16px; border: 2px solid rgba(255,255,255,0.3);
    border-top-color: #fff; border-radius: 50%;
    animation: spin 0.6s linear infinite; display: none;
  }
  .btn-analyze.loading .spinner { display: block; }
  .btn-analyze.loading .btn-text { display: none; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* --- Results --- */
  #results { display: none; }
  #results.visible { display: block; animation: fadeUp 0.4s ease; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }

  .results-header {
    text-align: center; margin-bottom: 2rem;
  }
  .results-header h2 {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem; font-weight: 400; margin-bottom: 0.25rem;
  }
  .results-header .sub { font-size: 0.85rem; color: var(--text-dim); }

  /* Score ring */
  .score-hero {
    display: flex; justify-content: center; gap: 3rem;
    margin-bottom: 2.5rem; flex-wrap: wrap;
  }
  .score-ring {
    position: relative; width: 150px; height: 150px;
  }
  .score-ring svg { width: 150px; height: 150px; transform: rotate(-90deg); }
  .score-ring .bg-circle { fill: none; stroke: var(--surface-3); stroke-width: 8; }
  .score-ring .fg-circle {
    fill: none; stroke-width: 8; stroke-linecap: round;
    transition: stroke-dashoffset 1s ease;
  }
  .score-ring .score-label {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    text-align: center;
  }
  .score-ring .score-label .number {
    font-family: 'DM Serif Display', serif;
    font-size: 2.2rem; line-height: 1;
  }
  .score-ring .score-label .grade { font-size: 0.75rem; color: var(--text-dim); margin-top: 2px; }

  .match-ring .fg-circle { stroke: var(--cyan); }

  /* Sections */
  .section { margin-bottom: 1.5rem; }
  .section-title {
    font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--text-muted);
    margin-bottom: 0.75rem; padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 8px;
  }
  .section-title .count {
    background: var(--surface-3); padding: 1px 7px; border-radius: 4px;
    font-size: 0.65rem; color: var(--text-dim);
  }

  /* Score breakdown bars */
  .breakdown-grid { display: grid; gap: 0.6rem; }
  .breakdown-item {
    display: grid; grid-template-columns: 130px 1fr 50px; align-items: center; gap: 12px;
    font-size: 0.82rem;
  }
  .breakdown-item .label { color: var(--text-dim); text-transform: capitalize; }
  .breakdown-item .bar-track {
    height: 6px; background: var(--surface-3); border-radius: 3px; overflow: hidden;
  }
  .breakdown-item .bar-fill {
    height: 100%; border-radius: 3px;
    transition: width 0.8s ease;
  }
  .breakdown-item .value { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; text-align: right; color: var(--text-dim); }

  /* Grammar issues */
  .issue-item {
    padding: 0.85rem 1rem; background: var(--surface-2);
    border-radius: var(--radius-sm); margin-bottom: 0.5rem;
    border-left: 3px solid var(--amber);
  }
  .issue-item .msg { font-size: 0.82rem; margin-bottom: 0.3rem; }
  .issue-item .ctx {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem;
    color: var(--text-muted); margin-bottom: 0.3rem;
  }
  .issue-item .sug { font-size: 0.78rem; color: var(--green); }

  /* Keywords */
  .kw-cloud { display: flex; flex-wrap: wrap; gap: 6px; }
  .kw-tag {
    display: inline-block; padding: 4px 10px; border-radius: 4px;
    font-size: 0.78rem; font-weight: 500;
    background: var(--surface-3); color: var(--text-dim);
    border: 1px solid var(--border);
  }
  .kw-tag.skill { border-color: var(--accent); color: var(--accent); background: var(--accent-glow); }
  .kw-tag.missing { border-color: var(--red); color: var(--red); background: var(--red-dim); }
  .kw-tag.matched { border-color: var(--green); color: var(--green); background: var(--green-dim); }

  /* Suggestions */
  .sug-list { list-style: none; }
  .sug-list li {
    padding: 0.6rem 0; font-size: 0.82rem; color: var(--text-dim);
    border-bottom: 1px solid var(--border);
    display: flex; gap: 8px;
  }
  .sug-list li:last-child { border-bottom: none; }
  .sug-list li::before {
    content: '→'; color: var(--accent); flex-shrink: 0; margin-top: 1px;
  }

  /* Paraphrases */
  .para-item {
    padding: 1rem; background: var(--surface-2);
    border-radius: var(--radius-sm); margin-bottom: 0.75rem;
  }
  .para-item .orig {
    font-size: 0.82rem; color: var(--text-muted);
    padding-bottom: 0.5rem; margin-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
  }
  .para-item .orig::before { content: 'Original: '; font-weight: 600; color: var(--red); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; }
  .para-item .improved { font-size: 0.82rem; color: var(--green); }
  .para-item .improved::before { content: 'Improved: '; font-weight: 600; color: var(--green); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; }

  /* JD match detail */
  .match-detail {
    display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem;
  }
  @media (max-width: 720px) { .match-detail { grid-template-columns: 1fr; } }
  .match-detail .col-title {
    font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--text-muted); margin-bottom: 0.5rem;
  }

  .results-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem;
  }
  @media (max-width: 720px) { .results-grid { grid-template-columns: 1fr; } }
  .results-grid .card.full { grid-column: 1 / -1; }

  /* Error */
  .error-msg {
    text-align: center; padding: 1.5rem;
    color: var(--red); background: var(--red-dim);
    border-radius: var(--radius); margin-bottom: 1rem;
    font-size: 0.9rem;
  }
</style>
</head>
<body>

<div class="topbar">
  <div class="logo">R</div>
  <h1>Resume Reviewer</h1>
  <span class="badge">AI-Powered</span>
</div>

<div class="container">
  <div class="upload-grid">
    <div class="card">
      <div class="card-label">Upload Resume</div>
      <div class="drop-zone" id="dropZone">
        <input type="file" id="fileInput" accept=".pdf,.docx">
        <div class="icon">&#128196;</div>
        <div class="label">Drop your <strong>PDF</strong> or <strong>DOCX</strong> here, or click to browse</div>
        <div class="file-name" id="fileName"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-label">Job Description (Optional)</div>
      <textarea id="jdInput" placeholder="Paste the target job description here to see how well your resume matches..."></textarea>
    </div>
  </div>

  <div class="action-row">
    <button class="btn-analyze" id="analyzeBtn" disabled>
      <span class="spinner"></span>
      <span class="btn-text">Analyze Resume</span>
    </button>
  </div>

  <div id="errorBox"></div>
  <div id="results">
    <div class="results-header">
      <h2>Analysis Results</h2>
      <div class="sub" id="metaSub"></div>
    </div>

    <div class="score-hero">
      <div class="score-ring" id="atsRing">
        <svg viewBox="0 0 150 150">
          <circle class="bg-circle" cx="75" cy="75" r="62"/>
          <circle class="fg-circle" cx="75" cy="75" r="62" stroke-dasharray="389.56" stroke-dashoffset="389.56"/>
        </svg>
        <div class="score-label">
          <div class="number" id="atsNumber">—</div>
          <div class="grade" id="atsGrade">ATS Score</div>
        </div>
      </div>
      <div class="score-ring match-ring" id="matchRing" style="display:none;">
        <svg viewBox="0 0 150 150">
          <circle class="bg-circle" cx="75" cy="75" r="62"/>
          <circle class="fg-circle" cx="75" cy="75" r="62" stroke-dasharray="389.56" stroke-dashoffset="389.56"/>
        </svg>
        <div class="score-label">
          <div class="number" id="matchNumber">—</div>
          <div class="grade">JD Match</div>
        </div>
      </div>
    </div>

    <div class="results-grid">
      <!-- ATS Breakdown -->
      <div class="card" id="breakdownCard">
        <div class="section-title">Score Breakdown</div>
        <div class="breakdown-grid" id="breakdownGrid"></div>
      </div>

      <!-- Suggestions -->
      <div class="card" id="suggestionsCard">
        <div class="section-title">Improvement Suggestions <span class="count" id="sugCount"></span></div>
        <ul class="sug-list" id="sugList"></ul>
      </div>

      <!-- Keywords -->
      <div class="card" id="keywordsCard">
        <div class="section-title">Skills &amp; Keywords Found <span class="count" id="kwCount"></span></div>
        <div class="kw-cloud" id="kwCloud"></div>
      </div>

      <!-- JD Match Detail -->
      <div class="card" id="jdCard" style="display:none;">
        <div class="section-title">Job Match Analysis</div>
        <div id="matchRec" style="font-size:0.85rem;color:var(--text-dim);margin-bottom:0.75rem;"></div>
        <div class="match-detail">
          <div>
            <div class="col-title">Matched Keywords</div>
            <div class="kw-cloud" id="matchedKw"></div>
          </div>
          <div>
            <div class="col-title">Missing Keywords</div>
            <div class="kw-cloud" id="missingKw"></div>
          </div>
        </div>
      </div>

      <!-- Grammar -->
      <div class="card full" id="grammarCard">
        <div class="section-title">Grammar &amp; Style Issues <span class="count" id="gramCount"></span></div>
        <div id="gramList"></div>
      </div>

      <!-- Paraphrases -->
      <div class="card full" id="paraCard">
        <div class="section-title">Sentence Improvements <span class="count" id="paraCount"></span></div>
        <div id="paraList"></div>
      </div>
    </div>
  </div>
</div>

<script>
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const fileName = document.getElementById('fileName');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const jdInput = document.getElementById('jdInput');
  const results = document.getElementById('results');
  const errorBox = document.getElementById('errorBox');

  let selectedFile = null;

  dropZone.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', () => { if (fileInput.files.length) handleFile(fileInput.files[0]); });

  function handleFile(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    if (!['pdf','docx'].includes(ext)) { alert('Please upload a PDF or DOCX file.'); return; }
    selectedFile = file;
    fileName.textContent = file.name + ' (' + (file.size / 1024).toFixed(1) + ' KB)';
    analyzeBtn.disabled = false;
  }

  analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    analyzeBtn.classList.add('loading');
    analyzeBtn.disabled = true;
    results.classList.remove('visible');
    errorBox.innerHTML = '';

    const form = new FormData();
    form.append('resume', selectedFile);
    form.append('job_description', jdInput.value);

    try {
      const resp = await fetch('/analyze', { method: 'POST', body: form });
      const data = await resp.json();
      if (data.error) { showError(data.error); return; }
      renderResults(data);
    } catch (err) {
      showError('Analysis failed. Make sure the server is running. ' + err.message);
    } finally {
      analyzeBtn.classList.remove('loading');
      analyzeBtn.disabled = false;
    }
  });

  function showError(msg) {
    errorBox.innerHTML = '<div class="error-msg">' + msg + '</div>';
  }

  function scoreColor(pct) {
    if (pct >= 75) return 'var(--green)';
    if (pct >= 50) return 'var(--amber)';
    return 'var(--red)';
  }

  function animateRing(ring, pct, color) {
    const circ = 389.56;
    const fg = ring.querySelector('.fg-circle');
    fg.style.stroke = color;
    setTimeout(() => { fg.style.strokeDashoffset = circ - (circ * pct / 100); }, 50);
  }

  function renderResults(data) {
    const ats = data.ats;
    document.getElementById('metaSub').textContent = data.word_count + ' words · ' + data.char_count + ' characters';

    // ATS ring
    document.getElementById('atsNumber').textContent = ats.total_score;
    document.getElementById('atsGrade').textContent = 'Grade: ' + ats.grade;
    animateRing(document.getElementById('atsRing'), ats.total_score, scoreColor(ats.total_score));

    // Breakdown
    const grid = document.getElementById('breakdownGrid');
    grid.innerHTML = '';
    for (const [key, val] of Object.entries(ats.breakdown)) {
      const pct = (val.score / val.max * 100);
      grid.innerHTML += '<div class="breakdown-item">' +
        '<span class="label">' + key.replace('_', ' ') + '</span>' +
        '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%;background:' + scoreColor(pct) + '"></div></div>' +
        '<span class="value">' + val.score + '/' + val.max + '</span></div>';
    }

    // Suggestions
    const sugList = document.getElementById('sugList');
    sugList.innerHTML = '';
    document.getElementById('sugCount').textContent = ats.suggestions.length;
    ats.suggestions.forEach(s => { sugList.innerHTML += '<li>' + esc(s) + '</li>'; });

    // Keywords
    const kwCloud = document.getElementById('kwCloud');
    kwCloud.innerHTML = '';
    const skills = data.keywords.skills_found || [];
    const kwbert = data.keywords.keybert || [];
    document.getElementById('kwCount').textContent = skills.length + kwbert.length;
    skills.forEach(s => { kwCloud.innerHTML += '<span class="kw-tag skill">' + esc(s) + '</span>'; });
    kwbert.forEach(k => { kwCloud.innerHTML += '<span class="kw-tag">' + esc(k.keyword) + ' <small style="opacity:0.5">' + k.score + '</small></span>'; });

    // JD Match
    const jdCard = document.getElementById('jdCard');
    const matchRing = document.getElementById('matchRing');
    if (data.jd_match.match_pct !== null) {
      jdCard.style.display = '';
      matchRing.style.display = '';
      document.getElementById('matchNumber').textContent = data.jd_match.match_pct + '%';
      animateRing(matchRing, data.jd_match.match_pct, scoreColor(data.jd_match.match_pct));
      document.getElementById('matchRec').textContent = data.jd_match.recommendation;
      const matchedKw = document.getElementById('matchedKw');
      const missingKw = document.getElementById('missingKw');
      matchedKw.innerHTML = '';
      missingKw.innerHTML = '';
      (data.jd_match.matched_keywords || []).forEach(k => { matchedKw.innerHTML += '<span class="kw-tag matched">' + esc(k) + '</span>'; });
      (data.jd_match.missing_keywords || []).forEach(k => { missingKw.innerHTML += '<span class="kw-tag missing">' + esc(k) + '</span>'; });
    } else {
      jdCard.style.display = 'none';
      matchRing.style.display = 'none';
    }

    // Grammar
    const gramList = document.getElementById('gramList');
    gramList.innerHTML = '';
    document.getElementById('gramCount').textContent = data.grammar.length;
    data.grammar.forEach(g => {
      gramList.innerHTML += '<div class="issue-item">' +
        '<div class="msg">' + esc(g.message) + '</div>' +
        '<div class="ctx">' + esc(g.context) + '</div>' +
        (g.suggestions.length ? '<div class="sug">Suggestion: ' + g.suggestions.map(esc).join(', ') + '</div>' : '') +
        '</div>';
    });

    // Paraphrases
    const paraList = document.getElementById('paraList');
    paraList.innerHTML = '';
    const paras = data.paraphrases.filter(p => p.suggestions.length > 0);
    document.getElementById('paraCount').textContent = paras.length;
    paras.forEach(p => {
      paraList.innerHTML += '<div class="para-item">' +
        '<div class="orig">' + esc(p.original) + '</div>' +
        p.suggestions.map(s => '<div class="improved">' + esc(s) + '</div>').join('') +
        '</div>';
    });

    results.classList.add('visible');
    results.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return HTML_PAGE
