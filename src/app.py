import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import extract_text, clean_text
from tfidf_model import tfidf_similarity
from bert_model import bert_similarity
from ranking import rank_candidates

# Set page config
st.set_page_config(page_title="AI Resume Matcher", layout="wide")

st.title("🤖 AI Resume Screening System")
st.write("Semantic Resume-Job Matching using TF-IDF and BERT")

# Detect base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
resume_folder = os.path.join(BASE_DIR, "data", "resumes")
job_file = os.path.join(BASE_DIR, "data", "job_descriptions", "job.txt")

# Load resumes
resume_texts = []
resume_names = []

files = os.listdir(resume_folder)

for file in files:
    if file.endswith(".pdf"):
        path = os.path.join(resume_folder, file)
        text = extract_text(path)
        cleaned = clean_text(text)
        resume_texts.append(cleaned)
        resume_names.append(file)

if len(resume_texts) == 0:
    st.error("No resumes found inside data/resumes/")
    st.stop()

# Load job description
with open(job_file, "r", encoding="utf-8") as f:
    job_description = clean_text(f.read())

# Model selection
model_choice = st.radio("Select Model", ["TF-IDF", "BERT"])

if st.button("Run Matching"):

    if model_choice == "TF-IDF":
        scores = tfidf_similarity(resume_texts, job_description)
    else:
        scores = bert_similarity(resume_texts, job_description)

    ranked = rank_candidates(scores, resume_names)

    # Convert to DataFrame
    df = pd.DataFrame(ranked)

    st.subheader("📊 Candidate Ranking")
    st.dataframe(df)

    # Visualization
    st.subheader("📈 Match Percentage Visualization")

    fig, ax = plt.subplots()
    ax.bar(df["name"], df["score"])
    ax.set_ylabel("Match %")
    ax.set_xlabel("Candidates")
    ax.set_title(f"{model_choice} Model Results")

    plt.xticks(rotation=45)
    st.pyplot(fig)