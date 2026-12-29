# What average recall hides: code and data

Code, search results for every question, generated answers and analysis for the paper *What Average Recall Hides: Blind Spots of Vector Search in Retrieval-Augmented Generation* by Ameerul Ali Shah Pattan.

Archived versions: https://doi.org/10.5281/zenodo.25463764 (always points to the newest version).

**What the paper shows.** At default settings, five open-source vector databases reach an average recall of 0.91 to 0.97. Yet 2% to 9% of the questions are blind spots: their closest passage is stored, the search does not return it, and no error is raised. On the main question set these questions contain 68% to 90% of the answers that turn from right to wrong. After a rebuild from identical data, 39% to 69% of them fail again, and 40% to 56% if the passages are also loaded in another order; of other questions with equally distant passages, 3% to 15% fail. A test on a sample of the collection understates the deepest failures; the paper explains why. Most blind spots can be found without exact search: if a second search with more effort finds a closer passage, the first one has failed. Two repairs are compared at about the same rate of searches: more effort for every search, and a second search only where the best match score is low. In the four products whose rates could be matched closely, the second is significantly better in five of eight cases on web queries and worse in one; on trivia and entity questions the first is significantly better in six of eight and never worse.

## Use it on your own database

`code/guard.py` is one file without dependencies other than NumPy. It wraps the search function of any client.

```python
from guard import Guard, audit, compare, self_test

def search(query, effort):                       # -> list of (id, similarity), best first; effort=None is the default
    ...                                          # e.g. hnsw_ef (Qdrant), hnsw.ef_search (pgvector), ef (Milvus);
                                                 # Weaviate and Chroma: ask for `effort` results and keep ten

failed = self_test(search, sample_of_queries)    # test without correct results: more effort must not find a better best match
audit(search, exact_search, sample_of_queries)   # test with correct results: average recall, share of blind spots and of complete misses
guarded = Guard(search)                          # repeats the 10% of searches with the lowest best match score
hits = guarded(query)                            # use in place of search(query, None)
mix = Guard(lambda q, effort: search(q, effort or 80), share=0.05)   # optional: somewhat more effort for every search, a second search for the lowest 5%

# which repair is better for your questions? Share of the queries that each one still gets wrong, seen by a search with much more effort
compare({"guard": guarded, "more effort": lambda q: search(q, 115), "mix": mix}, lambda q: search(q, 512), sample_of_queries)
```

`paper/paper_numbers3.py` replays the stored results of every product through this file, one question at a time.

Not in the paper: the mix of both repairs (half of the extra cost for each) was measured as well. It stayed within 0.6 points of the better repair on Natural Questions, MS MARCO and TriviaQA and was up to 3.0 points behind on PopQA (lists `MX` in `results/phaseV/`).

## What is here

| Path | Contents |
|---|---|
| `code/guard.py` | The guard (also as part of the mix), the test without correct results, the comparison of repairs by this test, and the test against exact search; `choose_share` sets the share of repeated searches from a sample |
| `code/engines.py` | One adapter per product: load with default settings, search |
| `code/run_guard.py`, `code/vclient.py`, `code/lat_repeat.py` | Default search, higher effort for all questions and the guard, through each product's public client; clean timing |
| `code/equal_cost.py`, `code/equal_cost2.py`, `code/equal_rates.py`, `code/phase_v_equal2.py`, `code/repeat_equal_cost.py` | The guard against the uniform effort that costs the same: 16 clients, three rounds in rotated order (Table 5); the same with the second embedding model; the rates with the questions of every set; the cost of one repeated search under load; `BUILD="32,200"` builds the denser pgvector graph |
| `code/run_pg_extra.py` | pgvector on samples of the collection, with a random loading order, and with queries from other fields; `code/run_pg_marco300k.py`: samples of the second collection |
| `paper/paper_numbers3.py` | Every number of the paper from the stored results: blind spots, complete misses, answer loss by group, repeats after a rebuild, shared wrong passages, guard, equal cost, other question sets |
| `code/phase_t_*.py` | White-box index (Faiss HNSW): builds, growth of the collections (`phase_t_growth2.py`, `phase_t_growth_marco.py`), size of the pockets (`phase_t_closest.py`, in samples `phase_t_pocket300k.py`), incoming links, loading order, cluster index (IVF), denser graph |
| `code/phase_s_*.py` | What the answers depend on: number and rank of the missing passages, measures of search quality against answer loss (`phase_s_measures.py`, `phase_s_measures2.py`), the test without correct results (`phase_s_meta.py`), the best match score as a sign (`phase_s_auc.py`), the choice of a repair by the test (`phase_s_choose.py`), answers that turn wrong and right (`phase_s_gross.py`), other shares of repeats, answerable questions, predictions from a sample, comparison of the measures (`phase_s_round8.py`, `phase_s_round9.py`), repeats after a rebuild on every question set and the growth of the second collection (`phase_s_round10.py`), the comparison of the repairs corrected for the rates measured on every question set (`phase_s_equalcheck.py`) |
| `code/phase_v_*.py` | Final numbers for the guard, the other question sets, the second embedding model and the second collection |
| `code/rag_answer.py`, `code/rag_answer_v.py`, `code/closed_book.py` | Answers of the language models (llama.cpp, most likely next word, one prompt per distinct context); the same questions without passages |
| `code/check_numbers.py`, `code/check_numbers2.py`, `code/check_numbers3.py`, `code/check_numbers4.py` | Recompute the numbers of the paper from the raw result files with plain loops, independently of the scripts in `paper/` |
| `code/phase_s_round12.py`, `code/phase_s_round12b.py`, `code/phase_s_round12c.py`, `code/phase_s_round13.py`, `code/phase_s_reach.py` | Effect of the size of the collection on complete misses (Equation 1), similarity ratio as a predictor and errors with one product left out (Table 3), other shares of repeated searches (Figure 3, drawn by `paper/fig3.py`; Figures 1 and 2: `paper/figs12.py`), recurrence against questions with equally distant passages, passages that can be reached over the links |
| `code/phase_s_round14.py`, `code/phase_s_round15.py`, `code/phase_t_growth_rule.py` | Random loading order in all products (Table 4, last row), the comparison of the repairs on the questions that the collection can answer (Table 7), samples as a warning of complete misses |
| `code/load_only_shuffled.py` | Random loading order in Qdrant, Weaviate, Chroma and Milvus (pgvector: `code/run_pg_extra.py shuffled`) |
| `code/kw_search.py`, `code/kw_all.py`, `code/phase_s_kw.py` | Keyword search (SQLite FTS5, BM25) over the same passages, and how many blind spots it makes up for |
| `code/embed.py`, `code/embed_second.py`, `code/embed_marco.py`, `code/answerable.py` | Embeddings and question filters |
| `paper/` | Scripts that produce the numbers, tables and figures of the paper from `results/` |
| `results/nq/` | Default builds, rebuilds and effort sweeps on 2.68 million passages, with answers |
| `results/phaseS/`, `results/phaseT/`, `results/phaseV/` | Derived results, white-box results, guard runs and their answers |
| `results/<set>/` | Runs on smaller BEIR collections |
| `data/` | Question ids, reference answers, sampled question sets, vector hashes |
| `code/exploratory/` | Analyses that the paper does not use |
| `reproducibility/` | Image digests, package versions, run logs, the plan for the runs with the second embedding model |

Passage vectors (4 GB per collection and embedding model) and index graphs are not included; `code/embed*.py` and `code/phase_t_mech.py` regenerate them.

## Reproduce

```bash
python3 -m venv venv && venv/bin/pip install -r reproducibility/requirements_client.txt
export VDB=$PWD LLAMA_BIN=/path/to/llama.cpp/bin MODELS=/path/to/gguf
bash code/prep_nq.sh                                                   # passages and embeddings
python code/embed_second.py qsets                                      # question sets
python code/phase_t_exact.py bge-small                                 # exact search
bash code/phaseV.sh run bge-small "qdrant weaviate chroma pgvector milvus" v1 14   # guard in five products
bash code/phaseV.sh equal "qdrant weaviate chroma pgvector milvus" v3 14   # guard and more effort for all at the same cost
python code/phase_t_mech.py bge-small 16 64 0                          # white-box index (repeat for builds 1 and 2)
python code/phase_t_top3000all.py bge-small nq && python code/phase_t_closest.py bge-small nq    # size of the pockets, blind spots in other indexes
python code/phase_t_growth2.py && python code/phase_t_growth_marco.py  # growth of the collections
bash code/phaseV.sh marco300k                                         # samples of the second collection in pgvector
MODES=EQ,U512 bash code/phaseV.sh run bge-small "qdrant weaviate chroma pgvector milvus" v5 14    # guard, uniform effort and mix on the other question sets
bash code/phaseV.sh equal2 minilm "qdrant weaviate chroma pgvector milvus" v5 14                    # all repairs at the same cost with the second embedding model
python code/phase_v_equal2.py && python code/phase_v_final.py && python paper/paper_numbers3.py     # final numbers
bash code/phaseV.sh rates bge-small "qdrant weaviate chroma pgvector milvus" 14                      # rates of both repairs with the questions of every set (also: marco)
UEF=203 RP=u203_ bash code/phaseV.sh rates marco weaviate 14                                          # the same in Weaviate with the uniform effort 203 (also: bge-small)
bash code/phaseV.sh shuffled4                                         # random loading order in four products
python code/run_pg_extra.py shuffled                                  # the same in pgvector (inside `phaseV.sh`, see there)
python code/phase_t_growth_rule.py                                    # samples as a warning of complete misses
for s in phase_s_round12 phase_s_round12b phase_s_round12c phase_s_round13 phase_s_round14 phase_s_round15 phase_s_reach; do python code/$s.py; done
for i in "" 2 3 4; do python code/check_numbers$i.py; done     # independent check
```

Products run one at a time in containers whose ports are bound to localhost. Every step resumes where it stopped.

## License

Code: MIT. Data and results: CC BY 4.0. BEIR, Natural Questions, TriviaQA, PopQA and MS MARCO remain under their own licenses.
