# Public demo

Live at [hipeilin.github.io/pub_rag](https://hipeilin.github.io/pub_rag/). It answers questions with the same retrieval, system prompt and model as `ask.py`.

```
browser (docs/, GitHub Pages)
   │  POST /ask  {"question": "..."}
   ▼
Cloudflare Worker (demo/worker/, https://pub-rag-demo.hipeilin.workers.dev)
   ├─ checks: origin, question length, rate limits (Durable Object)
   ├─ embeds the question: Workers AI, @cf/baai/bge-small-en-v1.5, CLS pooling
   ├─ retrieval ported from ask.py, over index.json bundled into the Worker
   ├─ off-topic: answered here, without calling Claude
   └─ Claude Haiku (claude-haiku-5-5), ask.py's system prompt and settings
   │
   ▼  {"answer": "...", "passages": [...]}
browser renders the answer, citations and sources
```

## Files

| Path | What it is |
|---|---|
| `worker/src/retrieval.js` | Retrieval, ported function by function from `ask.py` |
| `worker/src/prompt.js` | Model, max tokens, system prompt and user message, copied from `ask.py` |
| `worker/src/handler.js` | Request handling: checks, embedding, search, Claude call, error messages |
| `worker/src/limits.js` | Rate limits and daily cap (counts stored in a SQLite-backed Durable Object) |
| `worker/src/index.js` | Entry point: loads the index, warms up the search, exports the Durable Object |
| `worker/wrangler.jsonc` | Worker configuration and safeguard settings |
| `worker/test/` | Worker tests (`worker.test.mjs`) and tests for the page's answer rendering (`render.test.mjs`) |
| `parity/export_parity.py` | Exports what `ask.py` retrieves, for the parity test (free) |
| `parity/parity_test.mjs` | Checks that the JavaScript retrieval returns exactly the same passages |
| `parity/compare_embeddings.mjs` | Compares Workers AI embeddings with the local model's |
| `../docs/` | The page: `index.html`, `app.js`, `render.js`, `theme.js`, `style.css` |

## Same passages as `ask.py`

The parity test runs every question in `questions/*.txt` (76 distinct questions) plus 15 edge cases through `ask.py` and the JavaScript port, with the default settings and every ablation setup of `eval_retrieval.py`. It checks three layers: the building blocks (tokenizer, stemmer, BM25 statistics, name routing), the selection logic on Python's own scores, and the full pipeline from the query embedding. The result is identical passages for all 637 retrievals and identical off-topic decisions; embedding scores differ by less than 2e-7.

Exact parity needed three details: scores rounded to float32 as NumPy does, ties broken in the same order as Python's sort and `Counter`, and Unicode-aware word boundaries in the name-routing patterns.

```bash
.venv/Scripts/python demo/parity/export_parity.py   # free, writes parity_cases.json
node demo/parity/parity_test.mjs                    # exits with code 1 on any difference
```

Re-run it after changing `ask.py`'s retrieval, `retrieval.js` or `index.json`.

### Workers AI embeddings

The Worker embeds questions with Workers AI instead of the local sentence-transformers model. `compare_embeddings.mjs` measured the difference: with CLS pooling, the cosine similarity to the local embeddings is above 0.99999, and all 64 evaluation questions measured get the same passages (the 12 everyday questions were added later and have not been measured). **The Worker must ask for `pooling: "cls"`.** Workers AI's default is mean pooling, which changes the passages for 36 of the 64 questions. The index did not need rebuilding.

```bash
# needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in the environment; results are cached
node demo/parity/compare_embeddings.mjs
```

## Tests

```bash
cd demo/worker
npm install
npm test        # 46 tests, no network or API calls
```

The tests use fakes for Workers AI, the Durable Object storage and Anthropic's API (the real SDK with a fake `fetch`), and check the exact request sent to Claude, CORS, input checks, rate limits and every error path. `render.test.mjs` tests `docs/render.js` (escaping, citation links, lists); it lives here so that one `npm test` covers both, and `docs/` contains only the files the page serves.

## Safeguards

Set in `worker/wrangler.jsonc` under `vars`; change them there and redeploy.

| Setting | Value | Effect |
|---|---|---|
| `ALLOWED_ORIGINS` | `https://hipeilin.github.io` | Requests from any other origin get 403 |
| `MAX_QUESTION_CHARS` | 300 | Longer questions are rejected |
| `VISITOR_PER_MINUTE` | 5 | Per visitor (hashed IP address and date) |
| `VISITOR_PER_DAY` | 30 | Per visitor |
| `DAILY_CAP` | 300 | All visitors together; resets at midnight UTC |

The Worker's Anthropic key belongs to its own workspace in the Anthropic Console, with a monthly spend limit. When the limit is reached, visitors see "The demo's usage limit for this month has been reached." Visitor counts are kept only for the current day, as hashes; questions and IP addresses are not stored or logged. The Worker logs only outcomes (`answered` with token counts, `off_topic`, `limited`, errors), and Cloudflare's per-request invocation logs are off because they include the visitor's IP address.

## Deploying

From `demo/worker`, logged in with `npx wrangler login`:

```bash
npm test
npx wrangler deploy                          # also bundles ../../index.json
npx wrangler secret put ANTHROPIC_API_KEY    # only when setting or rotating the key
```

`index.json` is bundled at deploy time, so redeploy after rebuilding the index. The page deploys itself: GitHub Pages serves `docs/` from `main`.

**Rotating the key:** create a new key in the demo's Anthropic workspace, run `npx wrangler secret put ANTHROPIC_API_KEY`, then delete the old key.

**Pausing the demo:** disable the key in the Anthropic Console. Visitors then see "The demo can't answer questions right now", and off-topic questions still get their usual reply. No redeploy is needed.

**Logs:** `npx wrangler tail`, or the Worker's Logs tab in the Cloudflare dashboard.

## Local development (untested)

`app.js` sends questions to `http://localhost:8787/ask` when the page is served from `localhost`. To run the Worker locally, `npx wrangler dev` in `demo/worker` should work with a `.dev.vars` file (ignored by git) that contains `ANTHROPIC_API_KEY` and an `ALLOWED_ORIGINS` that includes the local page's origin. Workers AI runs on Cloudflare even in local development, and questions that reach Claude cost money.
