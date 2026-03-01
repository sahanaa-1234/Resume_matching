from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

def bert_similarity(resume_texts, job_description):

    embeddings = model.encode(resume_texts + [job_description])

    job_embedding = embeddings[-1]
    resume_embeddings = embeddings[:-1]

    scores = cosine_similarity(resume_embeddings, [job_embedding])

    return scores
