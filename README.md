# Ask My Papers: a RAG system over my PhD publications

A retrieval-augmented generation (RAG) system that answers questions about four research papers from my PhD in visual analytics, with citations to the passages it used. It was built and evaluated step by step: every retrieval component was added to fix a failure found in testing, and its contribution was measured with an ablation study and on held-out questions.

> **Demo:** [hipeilin.github.io/pub_rag](https://hipeilin.github.io/pub_rag/)

## At a glance

- **Answer quality** on 30 held-out questions: 25 fully correct and none wrong, vs 19 fully correct and 2 wrong for an embedding-only baseline (blind grading by Claude models).
- **Retrieval ablation:** BM25 and routing by name contribute most (key-phrase recall 0.875, vs 0.770 and 0.764 without them).
- **Public demo:** the Worker's retrieval code returns the same passages as the Python system in all 637 parity retrievals, and with Workers AI embeddings it gave the same passages on all 64 evaluation questions measured. The Worker has 46 automated tests.

## The papers

| Paper | System | Venue |
|---|---|---|
| Interactive Transformations and Visual Assessment of Noisy Event Sequences: An Application in En-Route Air Traffic Control | (no name) | IEEE PacificVis 2023, [doi:10.1109/PacificVis56936.2023.00017](https://doi.org/10.1109/PacificVis56936.2023.00017) |
| Revealing Interaction Dynamics: Multi-Level Visual Exploration of User Strategies with an Interactive Digital Environment | VISID | IEEE TVCG, [doi:10.1109/TVCG.2024.3456187](https://doi.org/10.1109/TVCG.2024.3456187) |
| Visual Extraction of Interaction Patterns Guided by Hierarchical Clustering and Process Mining | reVISID | IEEE TVCG, [doi:10.1109/TVCG.2025.3634837](https://doi.org/10.1109/TVCG.2025.3634837) |
| From Interaction to Systems Thinking: A Visual Analytics Approach for Exploring Pupils' Behavior in a Digital Learning Environment | BEHAVE | IEEE TVCG, [doi:10.1109/TVCG.2026.3759496](https://doi.org/10.1109/TVCG.2026.3759496) |

The system indexes the authors' versions (preprints) of these papers, shared with the co-authors' approval.

## Example

```
$ python ask.py "How does BEHAVE's clustering differ from VISID's?"

BEHAVE uses k-prototypes, which reduces to k-means for purely numerical input, so it can
handle mixed categorical and numerical features [2] ... VISID uses hierarchical clustering
with Ward's linkage, applied to the interaction sequences via a DTW-based dissimilarity
matrix [4] ...

Sources:
  [2] From Interaction to Systems Thinking ... | V. BEHAVE Overview > E. Cluster Panel
  [4] Revealing Interaction Dynamics ... | 5.3 Comparison View
  ...
```

## How it works

**Indexing** (`build_index.py`, free, runs locally)

1. Extracts text from the PDFs with PyMuPDF and cleans it: removes page furniture, the copyright notice, author footnotes and reference lists, and repairs words hyphenated across line breaks (keeping real hyphens such as "eye-tracking").
2. Detects section headings for both IEEE templates and splits each section into overlapping chunks of about 220 words.
3. Tags every chunk with its paper's system name (VISID, reVISID, BEHAVE), so search can tell papers about similar systems apart.
4. Adds two summary cards per paper, written from the papers (`papers/cards.json`): a summary card and a short key-facts card with the main numbers.
5. Adds a one-sentence generated context to each chunk (`contextualize.py`, see below).
6. Embeds everything with [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5).

**Contextual retrieval** (`contextualize.py`, one-time cost)

Claude Haiku reads each paper and writes one sentence per chunk saying what the chunk is about, e.g. which system, topic and key numbers. The sentence is added to the text used for embedding and keyword search, so passages can be found by their topic even when their own wording doesn't match the question. The contexts are used for retrieval only and are never shown to the answering model as source text. They are cached in `papers/contexts.json` by chunk content, so only changed chunks are reprocessed.

**Retrieval** (`ask.py`, free, runs locally)

- **Hybrid search:** embedding similarity and BM25 keyword search, merged with reciprocal rank fusion.
- **Routing by name:** questions that name a system or an alias (e.g. "air traffic control", "Tracing Carbon") search that paper on its own. Comparison questions first take passages in which one paper mentions the other.
- **Per-paper search for broad questions** ("which of the papers...", "the other papers", and general questions such as "these tools" or "this research"): each relevant paper contributes its best passages, after a relative relevance check.
- **Overview cap:** at most two passages from abstracts, introductions, related work and conclusions, so detail passages aren't crowded out.
- **Per-paper limit:** at most three passages from a paper the question doesn't name.
- **Off-topic threshold:** questions with no passage above a similarity of 0.55, and no reference to the papers, are answered without calling the API.

**Generation**

Claude Haiku (`claude-haiku-5-5`) answers from the retrieved passages only, cites each claim, refers to papers by name, and says "the retrieved passages don't mention X" instead of claiming a paper lacks something. The system prompt lists the four papers with a one-line plain description each, asks for plain language (abbreviations spelled out, technical terms briefly explained) so that readers outside the field can follow, and declines questions about the authors themselves, such as their skills or suitability for a job. Haiku thinks before answering (adaptive thinking, on by default); the thinking is not shown but counts toward the output limit of 4,000 tokens.

## Quick start

```bash
pip install -r requirements.txt

# Needed only for answering questions and for contextualize.py
export ANTHROPIC_API_KEY=sk-ant-...          # Windows: set it as a user environment variable

python build_index.py                         # rebuild index.json (free)
python ask.py "What future work do the papers propose?"
python ask.py "..." --show-passages           # also print the retrieved passages
```

`index.json` and `papers/contexts.json` are included, so you can ask questions without rebuilding or regenerating anything.

## Public demo

The [demo page](https://hipeilin.github.io/pub_rag/) answers questions with the same retrieval, prompt and model as `ask.py`.

- The page (`docs/`, served by GitHub Pages) sends only the question to a Cloudflare Worker (`demo/worker/`).
- The Worker embeds the question with the same bge-small model on Cloudflare Workers AI, runs the retrieval ported from `ask.py` to JavaScript, and asks Claude Haiku with the same system prompt and settings. Off-topic questions are answered without calling Claude.
- **Same passages as `ask.py`:** a parity test runs 91 questions (the 76 distinct evaluation questions plus 15 edge cases) through both implementations, with the default settings and every ablation setup. All 637 retrievals return identical passages. The Workers AI embeddings match the local model's (cosine similarity above 0.99999) and gave the same passages for all 64 evaluation questions measured (the everyday set was added later and hasn't been measured on Workers AI).
- **Safeguards:** requests are accepted only from the demo page; questions are limited to 300 characters; each visitor can ask 5 questions per minute and 30 per day, with a total cap per day; the Worker has its own API key with a monthly spend limit. Questions and IP addresses are not stored.

How it is built, tested and deployed: [demo/README.md](demo/README.md).

## Project structure

```
├── ask.py                 answer questions (retrieval + Claude Haiku)
├── build_index.py         PDFs -> index.json
├── contextualize.py       generate chunk contexts (one-time, paid)
├── compare_configs.py     answer-level evaluation: baseline vs final (paid)
├── eval_retrieval.py      retrieval-only evaluation and ablation (free)
├── EVALUATION.md          detailed evaluation results
├── index.json             the search index
├── papers/                preprints, titles.json, cards.json, contexts.json
├── questions/             evaluation question sets
├── demo/                  public demo: Cloudflare Worker and parity test
└── docs/                  demo page (GitHub Pages)
```

## Evaluation

The full write-up, including every held-out question with its score and the list of problems found and fixed, is in [EVALUATION.md](EVALUATION.md).

### Question sets

| File | Questions | Role |
|---|---|---|
| `smoke.txt` | 7 | Quick sanity check |
| `dev.txt` | 30 | Development set, used to find failures and tune retrieval |
| `heldout_1.txt` | 12 | Held out, written after the first retrieval fixes |
| `heldout_2.txt` | 6 | Held out, written after the per-paper search |
| `heldout_3.txt` | 12 | Held out, written after the cards and contextual retrieval |
| `everyday_questions.txt` | 12 | Plain-language questions from people who don't know the research (recruiters, coworkers), including two about the author rather than the papers |

Each question has an expected answer and a category: facts, numbers, methods, comparisons, cross-paper questions, false premises ("Why did VISID use process mining?", when it doesn't), questions the papers don't cover, and off-topic questions. Most also have key phrases that the answer passage must contain.

### Methods

- **Answer quality** (`compare_configs.py`): the baseline and the final system answer the same questions, and each answer is scored 0–2 against the expected answer (2 = correct and complete, 1 = partly correct, 0 = wrong or missing), with a separate check for claims the passages don't support and a 0–2 readability score for readers outside the field. The scoring was done by Claude models, not by hand: each grader saw the answers shuffled under random labels, without knowing which setup wrote which, and every claim flagged as unsupported was then checked against what the answering model actually saw. The scores are saved per answer in `results/blind_scores_20261217.json`.
- **Retrieval** (`eval_retrieval.py`): checks whether the retrieved passages contain the key phrases, with no API calls. It also runs an ablation: the final system (the `full` setup in `eval_retrieval.py`) with one component switched off at a time.

The **baseline** is the first version of the system: embedding search only, 5 passages, none of the retrieval components above. The **final** system is the one described under "How it works", with all the retrieval components (the `improved` configuration in `compare_configs.py`).

### Results

Both setups use the same final index, prompt and answering model; they differ only in their retrieval settings.

**Answer quality** (number of answers; 2 = fully correct, 1 = partly correct, 0 = wrong)

| Question set | System | Fully correct | Partly correct | Wrong |
|---|---|---|---|---|
| Development set (30) | Baseline | 19 | 8 | 3 |
| | Final | 29 | 1 | 0 |
| Held-out set 1 (12) | Baseline | 10 | 1 | 1 |
| | Final | 11 | 1 | 0 |
| Held-out set 2 (6) | Baseline | 4 | 2 | 0 |
| | Final | 4 | 2 | 0 |
| Held-out set 3 (12) | Baseline | 5 | 6 | 1 |
| | Final | 10 | 2 | 0 |
| **All held-out sets (30)** | **Baseline** | **19** | **9** | **2** |
| | **Final** | **25** | **5** | **0** |
| Everyday questions (12) | Baseline | 4 | 6 | 2 |
| | Final | 9 | 3 | 0 |

Readability rose from 1.2 (the final retrieval settings with the earlier prompt) to 1.7 (the final system), out of 2, after the plain-language rule was added, with accuracy unchanged on the development and held-out sets (54 of 60 answers fully correct before and after). In the final system's 72 answers, checking every flagged claim against the passages found three problems: one wording error ("fell" for an increase, with the right numbers), one misattribution (a need for scaffolding credited to reVISID's approach rather than the exhibit), and one correct detail from outside the passages ("PM4Py, a Python toolkit"). Off-topic questions were rejected without an API call. The final system costs about $0.0008 per question, the baseline about $0.0006.

**Retrieval ablation** (54 questions with key phrases, from all four sets)

| Setup | Mean key-phrase recall | All key phrases found |
|---|---|---|
| Final system | 0.875 | 42 of 54 |
| without BM25 | 0.770 | 38 |
| without routing by name | 0.764 | 37 |
| without per-paper search for broad questions | 0.855 | 40 |
| without overview cap | 0.866 | 42 |
| without per-paper limit | 0.875 | 42 |
| Baseline | 0.637 | 30 |

BM25 and routing by name contribute most. The per-paper limit changes nothing on these questions, but it is kept as a safeguard for cross-paper questions phrased in ways the broad-question detection doesn't catch. (The everyday set has no key phrases, so it isn't part of this test.)

**Embedding model.** Replacing bge-small with bge-base improved the system without BM25 (0.618 to 0.721) and the embedding-only baseline (0.547 to 0.579), but not the hybrid system as it was then (0.795 vs 0.779), because BM25 already catches the exact terms the larger model adds. bge-small was kept: it is about three times smaller and faster. (Measured on an earlier version, before the cards and contexts.)

### What the evaluation showed

- **Retrieval mattered more than the model.** Nearly every failure in testing traced back to which passages were retrieved, not to how Haiku answered. In an early, informal comparison on seven questions (the script is no longer part of the project), Haiku answered as accurately as Sonnet at a fraction of the cost.
- **Tagging chunks with their system name** fixed questions that plain embeddings got wrong, because "VISID" and "reVISID" look almost identical to an embedding model.
- **Key-phrase recall understates answer quality.** Several questions scored low in the retrieval test but were answered correctly from other passages that said the same thing.
- **People outside the field ask differently.** Plain-language questions ("What did the air traffic control project find?", "What were the main limitations of this work?") don't use the system names and rarely say "papers", so they missed the per-paper search and often drew on only two or three papers. Treating "these tools" and "this research" as broad questions, listing the papers in the prompt, and asking for plain language raised the everyday set from 7 to 9 fully correct of 12 and made the answers much easier to read.
- **RAG surfaced errors in the papers themselves.** Inconsistent answers led to several contradictions in the published papers (a reversed similarity scale, wrong years, a wrong aircraft ID), which were corrected in the preprints.

## Limitations

- **Broad questions needing one specific fact from every paper** are sometimes answered partially, when a paper's relevant passage isn't among its top three, or when a paper falls just below the per-paper relevance check. In the final run, "How does reVISID's dataset differ from the datasets used in the other papers?" covered only two of the four papers for this reason.
- **Count questions** depend on the key-facts cards; a number that only appears deep in a passage about something else can still be missed.
- **The evaluation is small and was scored by models, not people.** The held-out sets total 30 questions, and each setup was run once. Claude models graded Claude Haiku's answers, blind to the setup, so the scores may share the answering model's blind spots. The everyday set's expected answers have not yet been checked by the author.
- **Plain-language definitions can go beyond the passages.** To explain technical terms, Haiku sometimes adds a short general definition (for example, what complete-linkage clustering does) that the retrieved passages don't contain. Those checked were correct, but they have no citation.
- **The collection is small.** Four papers (about 60,000 tokens) would fit into a single prompt. RAG is used here because it gives cited passages, costs less per question, and the same design scales to much larger collections.

## Possible next steps

- **HyDE:** search with a hypothetical answer, to close the vocabulary gap for count questions.
- **A reranker** for broad questions.
- **A local open-weight model** compared with Haiku on the same question sets.

## Costs

Building the index and all retrieval are free and run locally. Answering costs about $0.0008 per question with Claude Haiku; most of the output tokens are Haiku's hidden thinking. Generating the chunk contexts is a one-time cost of well under a dollar for all four papers. The demo runs on Cloudflare's free plan; its only cost is the same Haiku cost per question.

## Author

Peilin Yu, PhD in visualization and media technology, Linköping University. [hipeilin.github.io](https://hipeilin.github.io)