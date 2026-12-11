# Project rules for Claude Code

This repository is a finished, evaluated RAG system over four research papers (see README.md and EVALUATION.md). The current work is a public demo: a Cloudflare Worker plus a chat page on this repository's GitHub Pages site.

## Costs: ask before spending money

These commands call the Anthropic API and cost money. Never run them without asking first:

- `python ask.py "<question>"` (any run that answers a question)
- `python compare_configs.py ...`
- `python contextualize.py` (unless with `--dry-run` or `--prune`)
- any request to the deployed Worker that reaches Claude

These are free and can be run freely: `python build_index.py`, `python eval_retrieval.py`, `python contextualize.py --dry-run`, `python contextualize.py --prune`, `python -m py_compile ...`, Node tests that don't call the API.

## Secrets

- Never write an API key into any file in this repository.
- The Worker's Anthropic key goes into Cloudflare's secret storage (`wrangler secret put ANTHROPIC_API_KEY`), and should be a separate key from the one used locally.
- Locally, the key lives in the `ANTHROPIC_API_KEY` environment variable.

## Behaviour must match the evaluated system

- The demo's retrieval must give the same passages as `ask.py` for the same question. Prove it with the parity test before changing anything else.
- Don't change retrieval parameters, the system prompt, or the index without being asked. If a change seems useful, propose it and test it with `eval_retrieval.py` first.

## Ask before

- creating accounts, deploying, or changing anything on Cloudflare or GitHub settings
- deleting files
- committing or pushing
