# Plan for the runs with the second embedding model (written 2026-12-27, before they start)

Data: the same 2,681,468 passages, embedded with all-MiniLM-L6-v2; one fresh default build of each of the five products; question sets NQ, TriviaQA and PopQA (15 cases).
Runs: `code/equal_cost2.py` finds, with 16 clients and NQ questions, the uniform effort that gives as many searches per second as the guard (10% repeated with effort 512). The mix is half of the way from the default to this effort for every search, and the lowest 5% repeated. Nothing is tuned on the results.

What is expected from the first model (20 cases; 19 were complete when this was written):
1. In every product, the guard removes the largest share of the blind spots on NQ, less on TriviaQA, least on PopQA.
2. The uniform effort of the same cost removes the largest share in Milvus and the smallest in Qdrant and Chroma, on every question set.
3. The test without correct results chooses the repair: search the questions with each repair and once with effort 512, count for how many questions the search with effort 512 finds a better best match, and take the repair with the smallest count. Expected: with all questions of a set this is the repair with the fewest blind spots in every case; with 1,000 random questions the choice leaves on average less than 0.1 points more blind spots than the better of guard and uniform effort.

Seen before: an earlier build with MiniLM (Qdrant and Milvus, with the efforts of the first model) is part of the data, so six of the 15 cases are not entirely new.
Whatever comes out is reported, also if it contradicts these points.
