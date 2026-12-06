# Q&A - queries (group12, ClickHouse)

One short answer per query in `scripts/db.py`. Details and SQL: [`docs/queries.md`](docs/queries.md).
Vectors are given by the id of a stored vector, and the query vectors are never returned as results.

---

**Query 1 - ground truth check (`db 1 <n_queries> <k>`)**
It runs the first n test queries through the HNSW index and compares the results with `ground_truth.csv` as
recall@k, reporting latency too. It is the earlier goal 8 benchmark, and n can be the whole test set. There is no
pass/fail threshold; recall is reported as measured.

**Query 2 - KNN of one vector (`db 2 <id> <k>`)**
It reads the vector by id and returns its k nearest neighbours using the HNSW index. It fetches k + 1 results and
drops the vector itself. `EF` sets the index's search accuracy, or `EF=exact` turns the index off.

**Query 3 - KNN of each vector in a set (`db 3 <ids> <k>`)**
It returns k nearest neighbours for every vector in the set, as one list per vector. ClickHouse's index needs one
fixed query vector per SQL query, so each vector is a separate search; `PARALLEL` (default 4) runs several at
once.

**Query 4 - KNN of a set in total (`db 4 <ids> <k>`)**
It returns k vectors in total: the k nearest to any member of the set, with the member each one is closest to.
It merges every member's k + |set| nearest neighbours, which gives the exact answer when the searches are exact.
All members of the set are excluded.

**Query 5 - sphere around a vector (`db 5 <id> <r>`)**
It returns every vector within cosine distance r (inclusive), nearest first, with no cap on the count. A distance
filter cannot use the HNSW index, so it is an exact scan of the whole table.

**Query 6 - sphere around a set (`db 6 <ids> <r>`)**
It returns the union: every vector within r of any member, listed once, with its closest member. One table scan
computes the distance to all members at once, and all members are excluded.

**Query 7 - tunnel between two vectors (`db 7 <id_a> <id_b> <r>`)**
Our proposal, still to be accepted at the class: a capsule, i.e. every vector within distance r of the straight
segment between a and b, with all vectors normalized. Results are sorted by position along the tunnel (0 at a,
1 at b). It is one exact scan; whether r should be Euclidean or cosine is still open.

**Query 10 - donut (`db 10 <id> <r1> <r3>`)**
It returns every vector with r1 ≤ distance ≤ r3, both boundaries inclusive; r1 is the inner radius and r3 the
outer one. It is the same exact scan as query 5 with a lower bound.

**Query 11 - batch analytics (`db 11 <ids> <r>`)**
For each vector it takes the distances to all vectors within r and reports count, mean, median, population
standard deviation, population variance and quartiles. Since quartiles versus a distribution is still open, it
also prints a histogram (`DISTRIBUTION` chooses). All vectors are handled in one table scan.

**Queries 8, 9 and 12**
Query 8 (cluster KNN) is parked; 9 (ANN or others) and 12 (Monte Carlo) are to be discussed at the next class.
None of them is implemented.

---

## Our query proposals

Proposals for the query our team still has to submit. Each one is used in ML or real systems and is not on the
course list yet. Vectors are given by id, as in the other queries.

**P1 - Near-duplicate detection**
Parameters: a set of vectors (or the whole table) and a distance ε. Returns all pairs of vectors closer than ε.
Deduplicating training data is a standard step before training: near-duplicate texts or images inflate some
examples, leak between train and test sets and waste compute (it is done for LLM pretraining corpora and image
datasets). The same query finds duplicate products in a catalogue or repeated documents in a search index.

**P2 - Reverse KNN**
Parameters: a vector and k. Returns all vectors that have the given vector among their own k nearest neighbours.
In recommendation systems this answers "which users would be recommended this item", e.g. to estimate the reach
of a new product or ad. It also measures hubness: in high-dimensional embeddings a few vectors appear in many
neighbour lists, which skews recommendations and KNN classifiers.

**P3 - Outlier detection by k-NN distance**
Parameters: k and m. Returns the m vectors with the largest distance to their k-th nearest neighbour, i.e. the
most isolated points. This is a classic anomaly score used for fraud detection, finding mislabelled or corrupted
training examples, and spotting inputs a model has never seen anything like.

**P4 - Diverse KNN (maximal marginal relevance)**
Parameters: a vector, k and a weight λ between relevance and diversity. Returns k results that are close to the
query but not close to each other, picked greedily. Retrieval for RAG uses it so an LLM gets k different passages
instead of k near-copies of one, and recommendation systems use it to avoid showing ten almost identical items.

**P5 - Analogy search**
Parameters: three vectors a, b, c and k. Returns the k nearest neighbours of b - a + c (the classic
"king - man + woman = queen"). It tests whether embeddings encode relations, a standard evaluation for word
embeddings like our glove dataset. In products it means "like this item, but in another style or category".

**P6 - Search with positive and negative examples**
Parameters: a set of positive vectors, a set of negative vectors and k. Returns the k vectors closest to the
positives and furthest from the negatives (e.g. nearest to the positives' centroid minus the negatives'). This is
relevance feedback: the user marks results as good or bad and the search adapts, as in "more like these, less like
those" in recommendation and search engines.

**P7 - Mutual nearest neighbours**
Parameters: a set of vectors and k. Returns the pairs where each vector is among the other's k nearest neighbours.
Mutual neighbours are much more reliable matches than one-sided ones, so they are used for entity matching between
two databases, aligning embeddings of two languages, matching image features, and batch correction of single-cell
biology data.

**P8 - Embedding drift between two sets**
Parameters: two sets of vectors (e.g. two id ranges). Returns the distance between their centroids and how far
each set's vectors are from the other set's nearest neighbours. Production ML systems monitor this to see when new
data no longer looks like the training data, which signals that a model should be retrained.

---

## Open questions for the next class

### Query 3 - KNN, set of vectors, k for each

- [ ] If query 3 is timed and compared across groups, is parallel execution allowed, or should every group report
  with one search at a time? Parallel results on an idle 4-core database look 2-4× faster.

### Query 7 - tunnel between two vectors

Proposal: the tunnel is a capsule, i.e. every vector within distance r of the straight segment from a to b.
Parameters: `db 7 <id_a> <id_b> <r>`; the width r is not in the original list and has to be added for any
definition.

Vectors are normalized first, so Euclidean distance matches cosine distance (squared Euclidean = 2 × cosine
distance). For a vector x, its position t on the segment (clamped to 0..1) and its distance to the segment are:

```math
t = \mathrm{clamp}\left(\frac{(x - a)\cdot(b - a)}{\lVert b - a \rVert^2},\ 0,\ 1\right), \qquad d(x) = \lVert x - (a + t\,(b - a)) \rVert \le r
```

Both endpoints are excluded. Output `id distance_to_segment position`, sorted by position from a (0) to b (1).

### Query 11 - batch analytics

- [ ] Should the distribution be reported as quartiles, as a histogram of distances, or both? The original list
  marks this with "?".
