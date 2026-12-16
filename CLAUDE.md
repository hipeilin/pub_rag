# Project rules for Claude Code

This repository is a finished, evaluated RAG system over four research papers (see README.md and EVALUATION.md). It has a live public demo: a Cloudflare Worker (`demo/worker/`) plus a page on this repository's GitHub Pages site (`docs/`, at https://hipeilin.github.io/pub_rag/). How the demo is built, tested and deployed is in `demo/README.md`.

## Costs: ask before spending money

These commands call the Anthropic API and cost money. Never run them without asking first:

- `python ask.py "<question>"` (any run that answers a question)
- `python compare_configs.py ...`
- `python contextualize.py` (unless with `--dry-run` or `--prune`)
- any request to the deployed Worker that reaches Claude (off-topic questions and rejected requests don't, but they count toward the demo's limits)

These are free and can be run freely: `python build_index.py`, `python eval_retrieval.py`, `python contextualize.py --dry-run`, `python contextualize.py --prune`, `python -m py_compile ...`, `.venv/Scripts/python demo/parity/export_parity.py`, `node demo/parity/parity_test.mjs`, `npm test` in `demo/worker`, `npm run build` in `demo/worker` (a dry run that deploys nothing).

## Secrets

- Never write an API key into any file in this repository.
- The Worker's Anthropic key goes into Cloudflare's secret storage (`wrangler secret put ANTHROPIC_API_KEY`), and is a separate key, in its own Anthropic workspace with a monthly spend limit, from the one used locally.
- Locally, the key lives in the `ANTHROPIC_API_KEY` environment variable.

## Behaviour must match the evaluated system

- The demo's retrieval must give the same passages as `ask.py` for the same question. After any change to `ask.py`'s retrieval, `demo/worker/src/retrieval.js` or `index.json`, run the parity test and check it passes with zero differences.
- `demo/worker/src/prompt.js` must stay identical to `ask.py`'s model, max tokens, system prompt and user message (the parity test checks this too).
- The Worker must embed questions with `pooling: "cls"`; Workers AI's default (mean pooling) gives different passages.
- Don't change retrieval parameters, the system prompt, or the index without being asked. If a change seems useful, propose it and test it with `eval_retrieval.py` first.

## Ask before

- creating accounts, deploying (`wrangler deploy`), setting secrets, or changing anything on Cloudflare or GitHub settings
- changing the demo's safeguards (`vars` in `demo/worker/wrangler.jsonc`)
- deleting files
- committing or pushing
