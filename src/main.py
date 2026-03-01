import os
from preprocessing import extract_text, clean_text
from tfidf_model import tfidf_similarity
from bert_model import bert_similarity
from ranking import rank_candidates

# ✅ Automatically detect project root folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

resume_folder = os.path.join(BASE_DIR, "data", "resumes")
job_file = os.path.join(BASE_DIR, "data", "job_descriptions", "job.txt")

resume_texts = []
resume_names = []

# ✅ Load resumes safely
if not os.path.exists(resume_folder):
    print("❌ Resume folder not found.")
    exit()

files = os.listdir(resume_folder)

if len(files) == 0:
    print("❌ No resumes found inside data/resumes/")
    exit()

for file in files:
    path = os.path.join(resume_folder, file)

    if file.endswith(".pdf"):
        text = extract_text(path)
        cleaned = clean_text(text)
        resume_texts.append(cleaned)
        resume_names.append(file)

# ✅ Load job description
if not os.path.exists(job_file):
    print("❌ Job description file not found.")
    exit()

with open(job_file, 'r', encoding='utf-8') as f:
    job_description = clean_text(f.read())

print("\n==============================")
print("🔍 Using TF-IDF Model")
print("==============================\n")

tfidf_scores = tfidf_similarity(resume_texts, job_description)
tfidf_ranked = rank_candidates(tfidf_scores, resume_names)

for r in tfidf_ranked:
    print(f"{r['name']} → {round(r['score'], 2)}% match")

print("\n==============================")
print("🤖 Using BERT Model")
print("==============================\n")

bert_scores = bert_similarity(resume_texts, job_description)
bert_ranked = rank_candidates(bert_scores, resume_names)

for r in bert_ranked:
    print(f"{r['name']} → {round(r['score'], 2)}% match")