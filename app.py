from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import re
import streamlit as st
import pdfplumber
from docx import Document

def read_resume(file):
    if file.name.lower().endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)
st.set_page_config(page_title="Resume Tuner")

STOP_WORDS = {"a", "an", "the", "and", "or", "to", "of", "in", "for", "with",
              "on", "is", "are", "be", "as", "we", "you", "our", "your",
              "will", "have", "this", "that", "at", "by", "from"}

def get_words(text):
    words = re.findall(r"[a-z0-9+#.]+", text.lower())
    return {w.strip(".") for w in words} - STOP_WORDS - {""}

def get_score(resume, jd):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume, jd])
    return cosine_similarity(vectors[0], vectors[1])[0][0]

def get_suggestions(resume, jd):
    prompt = f"""You are a resume editor.
Suggest better wording for this resume to suit the job description.
For each suggestion, show the original line, the improved line and the reason.
Never invent skills, experience or numbers.

RESUME:
{resume}

JOB DESCRIPTION:
{jd}"""
    reply = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3.2", "prompt": prompt, "stream": False,
              "options": {"num_ctx": 8192}},
        timeout=300,
    )
    reply.raise_for_status()
    return reply.json()["response"]

st.title("Resume Tuner")

file = st.file_uploader("Upload your resume", type=["pdf", "docx"])
jd = st.text_area("Paste the job description", height=200)

if st.button("Check my resume"):
    if not file or not jd.strip():
        st.warning("Add both a resume and a job description.")
    else:
        st.success("Got both files and text.")
        resume = read_resume(file)
        if not resume.strip():
            st.error("No text found. Upload a text PDF or DOCX, not a scanned image.")
            st.stop()
        resume_words = get_words(resume)
        jd_words = get_words(jd)

        st.subheader("Words found in your resume")
        st.write(", ".join(sorted(jd_words & resume_words)) or "None")

        st.subheader("Words missing from your resume")
        st.write(", ".join(sorted(jd_words - resume_words)) or "None")
        score = get_score(resume, jd)
        st.metric("Match score", f"{score:.0%}")
        try:
            with st.spinner("Writing suggestions..."):
                suggestions = get_suggestions(resume, jd)
            st.subheader("Suggestions")
            st.markdown(suggestions)
        except requests.RequestException as error:
            st.error(f"Could not get suggestions. Is Ollama running? ({error})")
        st.subheader("Suggestions")
        st.markdown(suggestions)