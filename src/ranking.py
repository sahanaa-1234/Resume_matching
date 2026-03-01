def rank_candidates(scores, resume_names):

    results = []

    for i in range(len(scores)):
        results.append({
            "name": resume_names[i],
            "score": float(scores[i][0] * 100)
        })

    ranked = sorted(results, key=lambda x: x["score"], reverse=True)

    return ranked
