# Recommendation Systems Lab

I use Python and the [MovieLens latest-small dataset](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) to build and compare movie recommenders. Each method starts with one movie someone liked. I use a Streamlit dashboard to look at the recommendations and evaluation results.

I'm interested in two questions: can a method find another movie the user liked, and does it recommend movies that actually resemble the starting movie? I've found that these aren't always the same thing.

## Recommenders

| Method | How it ranks movies |
| --- | --- |
| Content-based | Shared genres with the seed movie, with rating count and average rating as tie-breakers |
| Collaborative | Movies liked by other users who liked the seed, scored using the share of those users and their average rating |
| Popularity baseline | Movies with the most ratings of 4 stars or higher - it ignores the seed movie |
| Item-to-item | Cosine similarity between binary movie-by-user like vectors (rating >= 4 means a like) |
| Cosine + popularity | Weighted blend of item-to-item cosine and scaled overall like counts |
| Cosine + genre | Weighted blend of item-to-item cosine and genre overlap |

I use the popularity baseline as a point of comparison. It simply returns movies that many people rated highly. If another method beats it at finding a user's hidden liked movie, that suggests it is doing more than recommending generally popular movies. It doesn't prove that the recommendations are similar to the seed, though.

These six methods are in the dashboard and the hidden-movie evaluation. I'm also trying a [Tag Genome recommender](src/tag_genome.py), which compares precomputed movie-tag scores from GroupLens. That is a standalone experiment for now and isn't tied into the evaluation or dashboard yet. I tried SVD as well and the results are in my [evaluation notes](notebooks/evaluation_notes.md).

## Evaluation

In each trial, I hide one movie a user rated 4 stars or higher, use another movie they liked as the seed, and check whether the hidden movie appears in the top K recommendations. I remove the hidden rating before generating the list. All six methods get the same user, seed, and hidden movie for each trial.

The current run uses 100 users and 50 trials per user: **5,000 trials per method**. Hit Rate@20 is the percentage of trials where the hidden movie appears in the top 20:

| Method | Hit Rate@20 |
| --- | ---: |
| Collaborative | 12.66% |
| Cosine + popularity | 11.24% |
| Popularity baseline | 10.54% |
| Item-to-item | 8.80% |
| Cosine + genre | 7.70% |
| Content-based | 4.34% |

Collaborative filtering has the highest hit rate so far: 12.66%, compared with 10.54% for the popularity baseline. On this test, it does better than simply suggesting the movies most people like.

The evaluator also reports K=5 and K=10, plus Precision@K and Recall@K. Because I hide only one movie per trial, Recall@K is the same as Hit Rate@K, and Precision@K is Hit Rate@K divided by K.

This test measures whether a method can recover another movie the user liked. Someone who likes *Toy Story* might also like a horror movie, but a good list of movies similar to *Toy Story* could still miss that hidden horror movie. I also score a few recommendation lists by hand in my [evaluation notes](notebooks/evaluation_notes.md).

## Run locally

Run these commands from the repository root. Install the Python packages in your environment:

```bash
python3 -m pip install pandas numpy scikit-learn streamlit plotly pytest
```

The datasets and generated evaluation files are excluded from Git. Download ml-latest-small and create an output directory:

```bash
mkdir -p data outputs
curl -L --fail -o data/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip -q data/ml-latest-small.zip -d data
```

Run the evaluation before opening the dashboard. The dashboard reads `outputs/evaluation_summary.csv`, which the evaluation creates. The full run can take a while.

```bash
python3 src/evaluate_recommenders.py
streamlit run src/dashboard.py
```

Run the tests with:

```bash
python3 -m pytest tests/
```

### Optional: Tag Genome prototype

For the Tag Genome experiment, I use the [2021 GroupLens Tag Genome dataset](https://files.grouplens.org/datasets/tag-genome-2021/genome_2021_readme.txt). GroupLens provides the trained movie-tag scores. The full download is about 1.8 GB, but this experiment only needs `scores/tagdl.csv`.

```bash
curl -L --fail --retry 3 --continue-at - \
  -o data/genome_2021.zip \
  https://files.grouplens.org/datasets/tag-genome-2021/genome_2021.zip
unzip -j data/genome_2021.zip \
  movie_dataset_public_final/scores/tagdl.csv \
  -d data/tag-genome-2021
python3 src/tag_genome.py
```

The script prints an example list for *Jurassic Park*. It clips TagDL scores to 0–1, fills one missing score with that tag's average, and ranks movies present in both datasets. The datasets share 7,386 of the 9,742 movies in MovieLens latest-small. The lists for *Sense and Sensibility* and *Toy Story* looked good - their scores are in my [notes](notebooks/evaluation_notes.md). *Jurassic Park* also returned some broader action and adventure movies, so I'm checking more seeds before judging this method.

I haven't put Tag Genome in the Hit Rate@20 table. Its precomputed scores were built partly from ratings, so they could contain information related to ratings that my evaluation tries to hide.

## Project layout

- `src/`: recommenders, evaluation, and Streamlit dashboard
- `tests/`: automated tests for the recommenders and evaluation
- `notebooks/evaluation_notes.md`: investigations, example lists, and manual similarity checks
- `data/`: locally downloaded datasets, ignored by Git
- `outputs/`: generated evaluation CSVs, ignored by Git

MovieLens and Tag Genome data are provided by [GroupLens](https://files.grouplens.org/datasets/). Follow their dataset terms when using or sharing the data.
