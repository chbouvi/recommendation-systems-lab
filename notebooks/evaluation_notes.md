# Evaluation Notes

In this project, a movie is considered **relevant** if the user rated it highly. For example, I can treat ratings greater than or equal to `4.0` as relevant.

The goal of evaluation is to compare the recommender's top `K` recommendations against the movies the user actually liked.

## Precision@K

Precision@K measures how many of the top `K` recommendations were actually relevant.

```text
precision@K = relevant recommendations in the top K / K
```

Example:

Recommended top 5 movies: 5

Relevant recommendations in top 5: 2

```text
precision@5 = 2 / 5 = 0.40
```

In terms of this project:

```text
Of the movies I recommended, how many did the user actually like?
```

### True Positives

Movies that were recommended in the top `K` and were actually relevant.

### False Positives

Movies that were recommended in the top `K` but were not actually relevant.

## Recall@K

Recall@K measures how many of the user's relevant movies were recovered in the top `K` recommendations.

```text
recall@K = relevant recommendations in the top K / total relevant movies for that user
```

Example:

Relevant movies for the user: 3

Relevant movies found in top 5: 2

```text
recall@5 = 2 / 3 = 0.67
```

In terms of this project:

```text
Of the movies the user actually liked, how many did the recommender find?
```

### False Negatives

Movies that were relevant to the user but did not appear in the top `K` recommendations.

## Hit Rate@K

Hit Rate@K measures whether the recommender found at least one relevant movie in the top `K`.

```text
hit rate@K = 1 if at least one relevant item appears in the top K, otherwise 0
```

Example:

If at least one top 5 recommendation is relevant:

```text
hit rate@5 = 1
```

If none of the top 5 recommendations are relevant:

```text
hit rate@5 = 0
```

In terms of this project:

```text
Did the recommender find at least one movie the user actually liked?
```

## Simple Example

Top 5 recommendations:
[A, B, C, D, E]

Movies the user actually liked:
[B, D, X]

Relevant recommendations:
[B, D]

```text
precision@5 = 2 / 5 = 0.40
recall@5 = 2 / 3 = 0.67
hit rate@5 = 1
```

## Mental Model

- Precision@K: How many of my recommendations were good?
- Recall@K: How many of the user's liked movies did I recover?
- Hit Rate@K: Did I get at least one good recommendation?

## Comparing Recommenders

The evaluation now uses the same setup to compare content-based filtering, collaborative filtering, and a popular baseline.

Content-based:
Uses one seed movie title and recommends movies with similar genres.

Collaborative:
Uses one seed movie title, finds users who liked that movie, then recommends other movies those users liked.

Popular baseline:
Recommends movies with the most high ratings (>= `4.0`), excluding the seed movie.

## Initial Comparison Result

Using users 1-5, 50 trials per user, and K values of 5, 10, and 20, collaborative filtering was able to find hidden liked movies more often than the content-based recommender.

## Larger Comparison Result

Using 50 randomly selected users, 50 trials per user, and K values of 5, 10, and 20, collaborative filtering found hidden liked movies more often than the content-based recommender again. 

This evaluation ran 2,500 hidden-movie trials per recommender.

Example output: 

```text
Content-based Hit Rate@20: 0.0564
Collaborative Hit Rate@20: 0.2212
```

This makes sense because the collaborative recommender uses patterns in user ratings, while the content-based recommender only uses movie genres.

The evaluation output includes a summary table for comparing the recommender results.

## 100-User Comparison Result

Using 100 randomly selected users, 50 trials per user, and K values of 5, 10, and 20, collaborative filtering still found hidden liked movies more often than content-based.

The evaluation ran 5,000 hidden-movie trials per recommender.

Example output:

```text
Content-based Hit Rate@20: 0.0488
Collaborative Hit Rate@20: 0.1762
```

## Collaborative Ranking Explanation

The collaborative recommender first counts how many similar users liked each movie.

To make the count easier to compare, I convert it into a ratio:

```text
similar_user_like_ratio = similar_user_likes / total_similar_users
```

Then I combine that ratio with the average rating from similar users:

```text
collaborative_score = similar_user_like_ratio * average_similar_user_rating
```

Collaborative filtering also now filters possible recommendations by a minimum number of similar-user likes, which helps reduce recommendations with lower support.

## Comparison Result with New Collaborative Ranking

After normalizing the collaborative score, collaborative filtering still performed better than content-based filtering in the evaluation. The normalized score is also easier to interpret because it uses the share of similar users who liked each movie instead of only the count.

## Comparison Results with Minimum Support Filter

With the minimum support filter, stricter thresholds reduced low-support candidate movies, but lowered the metrics in evaluation. With minimum similar-user likes values of 2, 5, and 10, the metrics worsened as the value became stricter. The project will use the lighter default of 2 because it had better retrieval performance in this experiment.

## Popular Baseline Comparison

I added a popular baseline recommender that recommends movies with the most high ratings (>= `4.0`) globally, excluding the seed movie. This baseline doesn't use genres or similar-user behavior like the other recommenders.

In the latest 100-user evaluation with 50 trials per user, collaborative filtering performed best, the popular baseline placed second, and content-based filtering came third based on hidden-movie recovery, including Hit Rate@20.

Example Hit Rate@20 from an evaluation run:

```text
Content-based: 0.0494
Popular baseline: 0.1120
Collaborative filtering: 0.1834
```

This shows that collaborative filtering is learning more than general movie popularity in this setup. It also shows that content-based recommendations may be better for finding movies similar to others, but they are less effective for recovering hidden movies that users liked.

## Evaluation Data Leakage Fix

The evaluation now removes the target user's hidden movie rating before generating recommendations. This prevents the recommender from using the answer it's being tested on.

After this change, all methods had lower metrics, which suggests the previous evaluation had some data leakage. Collaborative filtering still achieved the best Hit Rate@20 and outperformed the popular baseline, so the main conclusion still holds under a stricter evaluation.

## Dashboard Interpretation

The dashboard now includes a method legend and chart caption so the evaluation results are easier to interpret. The main comparison is between the recommender methods (content-based and collaborative filtering) and the popular baseline. If a recommender beats the popular baseline, that suggests it is adding value beyond simply recommending generally popular movies.

The dashboard also includes a best method by metric summary table that finds the winning recommender for each metric and K value.

## Next Direction

- Explain the method comparison results more clearly.
- Review the collaborative filtering scoring formula.
- Improve collaborative filtering beyond the dashboard by adding stronger ranking logic.
- Improve the Streamlit dashboard with more charts and examples.
- Expand tests for evaluation metrics and dashboard logic.

## Next Session Checkpoint (October 14, 2026)

The current experiment is **single-seed hidden-movie retrieval**: use one liked movie as the seed and check whether a method finds another liked movie whose rating was hidden from the recommender's input. The hidden movie remains a candidate. Do not add a filter for every other movie the user has rated unless the project changes to a separate "recommend unseen movies to a user" task.

Start by rereading `src/collaborative_filtering.py` and the main evaluation path in `src/evaluate_recommenders.py`. Then sketch an item-to-item collaborative recommender: what data it needs, how it would rank movies related to one seed, and what it should do when the seed has too few ratings. Review that sketch with Codex before implementing it in small steps. Later, compare it with the existing methods using the same matched trials.

## Example Recommendation Check (November 8, 2026)

For *Sense and Sensibility (1995)*, the item-to-item list felt more relevant to me than the other lists. It included *Emma*, *Little Women*, and *Four Weddings and a Funeral*, while the popularity method mostly returned big hits that did not seem specific to the seed movie. This is just one example, though - item-to-item still scored below popularity on Hit Rate@20 in the current evaluation.

## Finding (November 17, 2026)

Out of 5,000 matched trials:

- Popularity hit 527 times (360 alone + 167 shared)
- Item-to-item hit 440 times (273 alone + 167 shared)

Item-to-item has a lower overall Hit Rate@20 than Popularity, but it found 273 hidden movies that Popularity missed.

## Next Session: Test a Hybrid Ranking

The two methods found different hidden movies, so I want to test whether combining them helps. A hybrid would give each candidate a cosine score based on its overlap with the seed movie and a popularity score based on its total number of 4+ ratings. Cosine is specific to the seed; popularity is the same regardless of seed.

Start by sketching how to scale and combine the two scores, then check the idea on a small example before coding it. Keep the current methods as comparisons. The hybrid should return one top-20 list and use the same hidden-movie trials, with the hidden rating removed from its input. It might improve Hit Rate@20, but it could also push good seed-specific matches down.

## First experiment:

`hybrid score = 0.8(cosine score) + 0.2(scaled popularity)`

- Scaled popularity: number of 4+ ratings for a movie divided by the largest such count in the training data. In the binary matrix, those counts are the row sums.

- No shared fans: use a cosine score of 0 for that candidate. score_candidates_from_seed() leaves those movies out of its dictionary, but the hybrid should still be able to consider them.

## Next Session: Check Whether Recommendations Are Actually Similar (November 18, 2026)

I want the project to recommend movies that make sense given the seed movie, not just recover another movie a user happened to like. Hit Rate@20 measures the second thing, so I need to check recommendation quality separately.

For *Sense and Sensibility (1995)*, item-to-item returned *Emma* and *Little Women*, which feel like good matches. The new hybrid put *The Shawshank Redemption*, *The Silence of the Lambs*, and *Pulp Fiction* at the top. Its popularity term seems to be pushing broadly liked movies above closer matches. The hybrid's Hit Rate@20 improved over popularity in the latest run, but that does not mean its movies are more similar to the seed.

Next time:

1. Pick around five seed movies with different genres and popularity levels. Save the top 10 from each method for each seed.
2. For each list, mark which movies I would actually consider similar to the seed, and write a short reason for any surprising results. Decide what "similar" means before changing scores: genre, story, tone, setting, or some combination.
3. Check whether the pattern from *Sense and Sensibility* repeats. If popularity keeps crowding out close matches, try a smaller popularity weight or use popularity only to break ties. Compare the new lists with the current lists and keep the same Hit Rate@20 evaluation as a separate check.

Do not tune the method around one movie. The goal is to understand where each approach works and where it fails.

## Are These Recommendations Even Similar?

Seed: Toy Story (1995)

Scores:
- 2: a strong match to the seed
- 1: some connection, but a questionable recommendation
- 0: unrelated

What counts as similar:
- Family movies about friendship and adventure

### Content-based:

- Shrek (2001) (2)
- Monsters, Inc. (2001) (2)
- Toy Story 2 (1999) (2)
- Who Framed Roger Rabbit? (1988) (2)
- Toy Story 3 (2010) (2)

### Collaborative:

- Shawshank Redemption, The (1994) (0)
- Forrest Gump (1994) (1)
- Star Wars: Episode IV - A New Hope (1977) (1)
- Pulp Fiction (1994) (0)
- Silence of the Lambs, The (1991) (0)

### Popular baseline:

- Shawshank Redemption, The (1994) (0)
- Forrest Gump (1994) (1)
- Pulp Fiction (1994) (0)
- Silence of the Lambs, The (1991) (0)
- Matrix, The (1999) (0)

### Item-to-item:

- Toy Story 2 (1999) (2)
- Star Wars: Episode IV - A New Hope (1977) (1)
- Sixth Sense, The (1999) (0)
- Lion King, The (1994) (2)
- Jurassic Park (1993) (2)

### Hybrid:

- Shawshank Redemption, The (1994) (0)
- Forrest Gump (1994) (1)
- Star Wars: Episode IV - A New Hope (1977) (1)
- Pulp Fiction (1994) (0)
- Silence of the Lambs, The (1991) (0)

## Pride & Prejudice (2005) Recommendation Check

Seed: Pride & Prejudice (2005)

Scores:
- 2: a strong match to the seed
- 1: some connection, but a questionable recommendation
- 0: unrelated

What counts as similar:
- Period romance, family and marriage pressures, social class.

### Content-based:

- Forrest Gump (1994) (1)
- American Beauty (1999) (0)
- Good Will Hunting (1997) (1)
- Titanic (1997) (2)
- Eternal Sunshine of the Spotless Mind (2004) (1)

### Collaborative:

- Clueless (1995) (2)
- Love Actually (2003) (1)
- Easy A (2010) (1)
- Dark Knight, The (2008) (0)
- Inception (2010) (0)

### Popular baseline:

- Shawshank Redemption, The (1994) (0)
- Forrest Gump (1994) (1)
- Pulp Fiction (1994) (0)
- Silence of the Lambs, The (1991) (0)
- Matrix, The (1999) (0)

### Item-to-item:

- Easy A (2010) (1)
- Girl Next Door, The (2004) (1)
- Pride and Prejudice (1995) (2)
- Jesus Camp (2006) (0)
- Clueless (1995) (2)

### Hybrid:

- Easy A (2010) (1)
- Girl Next Door, The (2004) (1)
- Pride and Prejudice (1995) (2)
- Clueless (1995) (2)
- Jesus Camp (2006) (0)

## Cosine + Genre Hybrid (November 23, 2026)

The movie checks above showed that cosine similarity can rank movies with overlapping fans but very different stories. Genre matching helped for *Toy Story*, while item-to-item found some closer matches for *Pride & Prejudice*. I added a method that combines those two signals. The earlier hybrid is now called `cosine-popularity` in the evaluator; this one is `cosine-genre`.

For each candidate with a positive item-to-item cosine score, the new method compares its genres with the seed's. Genre similarity is the number of shared genres divided by the number of distinct genres across both movies. The ranking score is `0.8 * cosine similarity + 0.2 * genre similarity`. Candidates with no shared liking users are left out for now.

I checked the genre calculation on a small example: identical genres score 1, `Drama|Romance` versus `Documentary|Drama` scores 1/3, and no shared genres scores 0. The combined-score test also passes. The dashboard has a separate tab showing the cosine, genre, and final scores.

Early example lists look better for *Toy Story* and *Pride & Prejudice*: *Toy Story 2*, *Monsters, Inc.*, and *Shrek* lead the first list, and the 1995 *Pride and Prejudice* leads the second. *Sense and Sensibility* still gets some broad Drama/Romance matches, so the blend has not solved every case.

### Evaluation result

The run finished with 5,000 matched trials per method. Cosine + genre had a Hit Rate@20 of 7.70% (385 hits), compared with 8.80% (440 hits) for item-to-item, 11.24% (562 hits) for cosine + popularity, and 12.66% (633 hits) for collaborative. Cosine + genre also scored below item-to-item at K=5 and K=10.

At K=20, both cosine + genre and item-to-item found the hidden movie in 292 trials. Item-to-item alone found it in 148 trials, and cosine + genre alone found it in 93. Adding genres changed which movies were recovered, but it did not improve overall hidden-movie recovery in this run.

This result does not tell me whether its recommendations feel more similar to the seed. The movie checks below look at that separately.

## Cosine + Genre Similarity Check (November 29, 2026)

Use the same scale as the earlier movie checks: 2 = strong match, 1 = some connection but questionable, 0 = unrelated. Score each movie against the seed, then note any results that surprised me.

### Toy Story (1995)

What counts as similar: Family movies about friendship and adventure.

- Toy Story 2 (1999) (2)
- Monsters, Inc. (2001) (2)
- Shrek (2001) (2)
- Finding Nemo (2003) (2)
- Aladdin (1992) (2)

Total: 10/10

Notes:

### Pride & Prejudice (2005)

What counts as similar: Period romance, family and marriage pressures, social class.

- Pride and Prejudice (1995) (2)
- Duchess, The (2008) (2)
- Easy A (2010) (1)
- Walk to Remember, A (2002) (1)
- Roman Holiday (1953) (1)

Total: 7/10

Notes:
- *The Duchess* is the closest of these four: period setting, marriage pressure, and social class.
- The other three have some romance or social pressure, but differ more in setting and story.

### Comparison

Did cosine + genre give better matches than item-to-item and content-based for either seed?
- Toy Story: Better than item-to-item (7/10), tied with content-based (10/10).
- Pride & Prejudice: Yes, slightly (7/10 versus 6/10 for item-to-item and 5/10 for content-based).

## Sense and Sensibility (1995) Recommendation Check

Use the same 0–2 scale as above. Score each recommendation for how well it matches the seed, not whether it is a good movie on its own.

What counts as similar: Period romance, family and marriage pressure, and social class.

### Content-based

- Forrest Gump (1994) (0)
- American Beauty (1999) (0)
- Good Will Hunting (1997) (0)
- Titanic (1997) (1)
- Eternal Sunshine of the Spotless Mind (2004) (1)

Total: 2/10

### Item-to-item

- Dead Man Walking (1995) (0)
- Monsoon Wedding (2001) (1)
- Beautiful Girls (1996) (1)
- Emma (1996) (2)
- Amadeus (1984) (0)

Total: 4/10

### Cosine + genre

- Sliding Doors (1998) (1)
- William Shakespeare's Romeo + Juliet (1996) (1)
- Jerry Maguire (1996) (1)
- Leaving Las Vegas (1995) (0)
- Talk to Her (Hable con Ella) (2002) (0)

Total: 3/10

Notes on surprising matches:
- *Emma* is the closest match here: another Austen period story about romance and class.
- *Monsoon Wedding* has family and marriage pressure, but a very different setting and tone.
- *Romeo + Juliet* has romance and family conflict, but its modern setting and tragic, heightened tone make it a loose match.
- The other modern romances share relationship themes without much of the seed's setting or story. These scores are provisional, based on their plots.

Did cosine + genre improve on the other two methods for this seed? It scored above content-based (2/10) but below item-to-item (4/10) on these provisional scores.

### Seed genre coverage experiment

I tried dividing the shared genre count by the number of genres on the seed, instead of by the total distinct genres across both movies. For *Sense and Sensibility*, this gives both *Emma* and *Sliding Doors* a genre score of 1.0. With the same 0.8 cosine / 0.2 genre blend, *Emma* moved from 12th to 2nd and *Sliding Doors* moved from 1st to 4th.

The new top five were *Beautiful Girls*, *Emma*, *Don Juan DeMarco*, *Sliding Doors*, and *Romeo + Juliet*. All five got full genre credit. *Beautiful Girls* and *Emma* also had the same cosine score, so the new genre score could not distinguish them. This fixes the extra-genre penalty on *Emma*, but does not clearly improve the whole list. The dashboard and evaluation still use the original genre formula.

### Checking MovieLens tags

The tags file has tags for 1,572 of 9,742 movies. *Sense and Sensibility* and *Emma* both have a "Jane Austen" tag; *Persuasion* does too. *Sliding Doors* has "alternate universe," and *Beautiful Girls* has no tags. This gives a more specific clue than Drama/Romance, but most movies have no tags.

I tried adding 0.05 to the existing cosine + genre score whenever a candidate shared at least one tag with the seed. For *Sense and Sensibility*, *Persuasion* moved from 7th to 1st and *Emma* from 12th to 2nd. The top five for *Toy Story* and *Pride & Prejudice* did not change in this small check. I did not change the recommender yet.

An exact tag match can also be misleading. *Pride & Prejudice* is tagged "In Netflix queue," which appears on 131 movies and has nothing to do with story similarity. Any tag bonus would need to handle generic tags like that.

### SVD Experiment

Tried SVD with 100 components on the same 5,000 hidden-movie trials, refitting without the hidden rating. Hit Rate@20 was 7.60%, below basic item-to-item cosine (8.80%). It moved Emma to 5th for Sense and Sensibility, but also put The Sixth Sense near the top for Toy Story. It seems to capture shared audiences more than the kind of movie similarity I want.

## Tag Genome Similarity Check (November 30, 2026)

I tried the 2021 Tag Genome's `tagdl.csv` scores as movie descriptions. I clipped scores to 0–1, filled one missing movie-tag score with that tag's average, and ranked candidates by cosine similarity to the seed's tag-score vector. The Tag Genome overlaps with 7,386 of the 9,742 movies in this project, so these lists only include movies in both datasets. This is a first look at similar movies, not a Hit Rate@20 result.

Rate each movie against the seed: **2** = strong match, **1** = some connection but questionable, **0** = unrelated. Use **?** if I don't know enough to score it; don't count that as zero. The top-five subtotal can be compared with my earlier five-movie checks. Fill in a subtotal only after all five movies have scores.

### Sense and Sensibility (1995)

What counts as similar: Period romance, family and marriage pressures, and social class.

1. Pride and Prejudice (1995) (2)
2. Pride and Prejudice (1940) (2)
3. Pride & Prejudice (2005) (2)
4. Persuasion (1995) (2)
5. Emma (1996) (2)
6. Mansfield Park (1999) (2)
7. Shakespeare in Love (1998) (1)
8. Jane Eyre (1996) (2)
9. Possession (2002) (1)
10. Persuasion (2007) (2)

Top-five subtotal: 10/10
Top-ten total: 18/20

Notes: These movie recommendations are some of the best I've seen thus far in this lab.

### Toy Story (1995)

What counts as similar: Family movies about friendship and adventure.

1. Monsters, Inc. (2001) (2)
2. Toy Story 2 (1999) (2)
3. A Bug's Life (1998) (2)
4. Finding Nemo (2003) (2)
5. Toy Story 3 (2010) (2)
6. Ratatouille (2007) (2)
7. The Incredibles (2004) (2)
8. Shrek (2001) (2)
9. Up (2009) (2)
10. Ice Age (2002) (2)

Top-five subtotal: 10/10
Top-ten total: 20/20

Notes: Again, all very good recommendations. Possibility of a bias between movies from Pixar or similar production companies.

