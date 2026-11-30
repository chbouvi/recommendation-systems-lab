import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/ml-latest-small/movies.csv").set_index("movieId")

def score_tag_genome_candidates(genome, seed_id):
    shared_ids = genome.index.intersection(movies.index)

    if seed_id not in shared_ids:
        return pd.Series(dtype=float)

    candidate_vectors = genome.loc[shared_ids]
    similarities = cosine_similarity(candidate_vectors, genome.loc[[seed_id]]).ravel()
    scores = pd.Series(similarities, index=shared_ids).drop(seed_id)

    return scores

def create_matrix():
    tag_scores = pd.read_csv(
        "data/tag-genome-2021/tagdl.csv",
        dtype={"tag": "category", "item_id": "int32", "score": "float32"}
    )

    genome = tag_scores.pivot(index="item_id", columns="tag", values="score")
    genome = genome.clip(lower=0, upper=1)
    genome = genome.fillna(genome.mean())

    return genome

if __name__ == "__main__":
    genome = create_matrix()
    scores = score_tag_genome_candidates(genome, 480)

    top_10 = scores.nlargest(10)
    print(pd.DataFrame({
        "title": movies.loc[top_10.index, "title"],
        "similarity": top_10
    }))

    print(genome.loc[480].nlargest(15))
