from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def tfidf_similarity(resume_texts, job_description):

    documents = resume_texts + [job_description]

    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(documents)

    job_vector = matrix[-1]
    resume_vectors = matrix[:-1]

    scores = cosine_similarity(resume_vectors, job_vector)

    return scores
