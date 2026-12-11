/**
 * compare_embeddings.mjs: compare Workers AI embeddings (@cf/baai/bge-small-en-v1.5) with
 * the local ones (sentence-transformers, as used by ask.py and build_index.py).
 *
 * The local model uses CLS pooling. Workers AI uses mean pooling unless asked for "cls",
 * so both are measured. For every question in parity_cases.json it reports:
 *   A. cosine similarity between the Workers AI and the local query embedding
 *   B. whether retrieval (the JavaScript port, same index) returns the same passages and
 *      the same off-topic decision as ask.py when given the Workers AI embedding
 * and, for the passages:
 *   C. cosine similarity between Workers AI (CLS) passage embeddings and index.json
 *   D. retrieval if the index were rebuilt with Workers AI (passages and queries both from
 *      Workers AI), compared with ask.py
 *
 * Needs two environment variables (never put them in a file in this repository):
 *   CLOUDFLARE_ACCOUNT_ID   CLOUDFLARE_API_TOKEN (a token with Workers AI permissions)
 *
 * Usage (from the project folder, after export_parity.py):
 *   node demo/parity/compare_embeddings.mjs --dry-run   # what would be sent; no requests
 *   node demo/parity/compare_embeddings.mjs             # calls Workers AI once, caches the result
 *   node demo/parity/compare_embeddings.mjs --refresh   # call Workers AI again
 *
 * Responses are cached in demo/parity/workers_ai_embeddings.json (not committed), so the
 * analysis can be re-run without new requests. About 90,000 input tokens in total, well
 * inside the Workers AI free daily allocation.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import * as R from "../worker/src/retrieval.js";

const MODEL = "@cf/baai/bge-small-en-v1.5";
const BATCH = 100;                       // max texts per request (Workers AI input schema)

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..", "..");
const CACHE = join(HERE, "workers_ai_embeddings.json");
const args = new Set(process.argv.slice(2));

const indexData = JSON.parse(readFileSync(join(ROOT, "index.json"), "utf-8"));
const index = R.loadIndex(indexData);
const data = JSON.parse(readFileSync(join(HERE, "parity_cases.json"), "utf-8"));
const cases = data.cases;

// The exact strings build_index.py embeds for each passage.
const passageTexts = indexData.chunks.map((r) =>
  `${r.paper}` + (r.system ? ` (${r.system})` : "") + ` | ${r.section}\n`
  + (r.context ? `${r.context}\n` : "") + r.text);
const queryTexts = cases.map((c) => R.QUERY_INSTRUCTION + c.question);

// ---------------------------------------------------------------- Workers AI

async function embedBatch(texts, pooling) {
  const { CLOUDFLARE_ACCOUNT_ID: account, CLOUDFLARE_API_TOKEN: token } = process.env;
  const url = `https://api.cloudflare.com/client/v4/accounts/${account}/ai/run/${MODEL}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify({ text: texts, pooling }),
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok || !body.success) {
    const errors = (body.errors || []).map((e) => `${e.code}: ${e.message}`).join("; ");
    throw new Error(`HTTP ${res.status} ${errors || res.statusText}`);
  }
  if (body.result.pooling && body.result.pooling !== pooling) {
    throw new Error(`asked for ${pooling} pooling, got ${body.result.pooling}`);
  }
  return body.result.data;
}

/** Embed all texts in batches. A failing batch is retried text by text to find the culprit. */
async function embedAll(texts, pooling, label) {
  const out = [];
  const errors = [];
  for (let start = 0; start < texts.length; start += BATCH) {
    const batch = texts.slice(start, start + BATCH);
    try {
      out.push(...await embedBatch(batch, pooling));
    } catch (e) {
      console.log(`  ${label}: batch ${start}-${start + batch.length - 1} failed (${e.message}); retrying one by one`);
      for (let j = 0; j < batch.length; j++) {
        try {
          out.push((await embedBatch([batch[j]], pooling))[0]);
        } catch (e2) {
          out.push(null);
          errors.push({ item: start + j, error: e2.message });
        }
      }
    }
    console.log(`  ${label}: ${Math.min(start + BATCH, texts.length)}/${texts.length}`);
  }
  return { vectors: out, errors };
}

// ---------------------------------------------------------------- vectors

const norm = (v) => Math.sqrt(v.reduce((a, x) => a + x * x, 0));
function cosine(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot / (norm(a) * norm(b));
}
const normalized = (v) => { const n = norm(v); return v.map((x) => x / n); };
function stats(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const mean = s.reduce((a, x) => a + x, 0) / s.length;
  return `min ${s[0].toFixed(4)}, median ${s[Math.floor(s.length / 2)].toFixed(4)}, ` +
         `mean ${mean.toFixed(4)}, max ${s[s.length - 1].toFixed(4)}`;
}

// ---------------------------------------------------------------- main

if (args.has("--dry-run")) {
  console.log(`Would embed with ${MODEL}:`);
  console.log(`  ${queryTexts.length} questions x 2 pooling modes (cls, mean), ` +
              `${Math.ceil(queryTexts.length / BATCH) * 2} requests`);
  console.log(`  ${passageTexts.length} passages with cls pooling, ${Math.ceil(passageTexts.length / BATCH)} requests`);
  const bySource = {};
  for (const c of cases) bySource[c.source] = (bySource[c.source] || 0) + 1;
  console.log(`  questions by source: ${Object.entries(bySource).map(([s, n]) => `${s}: ${n}`).join(", ")}`);
  console.log(`  e.g. ${JSON.stringify(queryTexts[0])}`);
  const missing = ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"].filter((v) => !process.env[v]);
  console.log(missing.length ? `Missing environment variables: ${missing.join(", ")}` : "Credentials found.");
  process.exit(0);
}

let wa;
if (existsSync(CACHE) && !args.has("--refresh")) {
  wa = JSON.parse(readFileSync(CACHE, "utf-8"));
  console.log(`Using cached Workers AI embeddings from ${wa.created} (--refresh to call again)\n`);
} else {
  const missing = ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"].filter((v) => !process.env[v]);
  if (missing.length) {
    console.error(`Set ${missing.join(" and ")} first (see the comment at the top of this file).`);
    process.exit(2);
  }
  console.log(`Calling Workers AI (${MODEL})`);
  wa = {
    created: new Date().toISOString(), model: MODEL,
    questions: cases.map((c) => c.question),
    query_cls: await embedAll(queryTexts, "cls", "questions, cls"),
    query_mean: await embedAll(queryTexts, "mean", "questions, mean"),
    passage_cls: await embedAll(passageTexts, "cls", "passages, cls"),
  };
  writeFileSync(CACHE, JSON.stringify(wa));
  console.log(`Cached in ${CACHE}\n`);
}
if (JSON.stringify(wa.questions) !== JSON.stringify(cases.map((c) => c.question))) {
  console.error("The cache is for a different set of questions; run with --refresh.");
  process.exit(2);
}
for (const key of ["query_cls", "query_mean", "passage_cls"]) {
  for (const e of wa[key].errors) console.log(`Workers AI error (${key}, item ${e.item}): ${e.error}`);
}

// A. Query embeddings
console.log("A. Question embeddings: cosine similarity, Workers AI vs local");
const cos = {};
for (const pooling of ["cls", "mean"]) {
  const vecs = wa[`query_${pooling}`].vectors;
  cos[pooling] = cases.map((c, i) => (vecs[i] ? cosine(vecs[i], c.query_embedding) : NaN));
  const norms = vecs.filter(Boolean).map(norm);
  console.log(`  ${pooling.padEnd(4)}: ${stats(cos[pooling].filter((x) => !Number.isNaN(x)))}` +
              `  (vector length ${stats(norms)})`);
}

// B. Retrieval with Workers AI question embeddings, same index
function compareRetrieval(idx, vectorFor) {
  const rows = [];
  cases.forEach((c, i) => {
    const v = vectorFor(i);
    if (!v) return;
    const s = R.search(idx, normalized(v), c.question);
    const js = s.passages.map((p) => p.id);
    const py = c.retrieved.full;
    const overlap = js.filter((id) => py.includes(id)).length;
    rows.push({ i, question: c.question, same: JSON.stringify(js) === JSON.stringify(py),
                sameSet: overlap === py.length && js.length === py.length, overlap, n: py.length,
                offTopicSame: s.offTopic === c.off_topic, best: s.bestSimilarity, pyBest: c.best_similarity });
  });
  return rows;
}
function reportRetrieval(rows) {
  const same = rows.filter((r) => r.same).length;
  const sameSet = rows.filter((r) => !r.same && r.sameSet).length;
  const offTopicDiff = rows.filter((r) => !r.offTopicSame);
  console.log(`    identical passages in identical order: ${same}/${rows.length}`);
  console.log(`    same passages, different order:        ${sameSet}/${rows.length}`);
  console.log(`    different passages:                    ${rows.length - same - sameSet}/${rows.length}`);
  for (const r of rows.filter((x) => !x.sameSet)) {
    console.log(`      ${r.overlap}/${r.n} shared  cos(cls) ${cos.cls[r.i].toFixed(4)}  ${r.question}`);
  }
  console.log(`    off-topic decision differs: ${offTopicDiff.length}`);
  for (const r of offTopicDiff) {
    console.log(`      ${r.question} (best similarity local ${r.pyBest.toFixed(4)}, here ${r.best.toFixed(4)})`);
  }
}

console.log("\nB. Retrieval with Workers AI question embeddings and the current index.json, vs ask.py");
for (const pooling of ["cls", "mean"]) {
  console.log(`  ${pooling} pooling:`);
  reportRetrieval(compareRetrieval(index, (i) => wa[`query_${pooling}`].vectors[i]));
}

// C. Passage embeddings
console.log("\nC. Passage embeddings (cls): cosine similarity, Workers AI vs index.json");
const pv = wa.passage_cls.vectors;
const pcos = indexData.chunks.map((c, i) => (pv[i] ? cosine(pv[i], c.embedding) : NaN));
console.log(`  ${stats(pcos.filter((x) => !Number.isNaN(x)))}`);
const lowest = pcos.map((x, i) => [x, i]).filter(([x]) => !Number.isNaN(x)).sort((a, b) => a[0] - b[0]).slice(0, 5);
for (const [x, i] of lowest) {
  console.log(`    ${x.toFixed(4)}  ${indexData.chunks[i].id} ${indexData.chunks[i].section.slice(0, 60)}`);
}

// D. A hypothetical index rebuilt with Workers AI
if (pv.every(Boolean)) {
  const dim = index.dim;
  const matrix = new Float32Array(pv.length * dim);
  pv.forEach((v, i) => matrix.set(normalized(v), i * dim));
  const waIndex = { ...index, matrix };
  console.log("\nD. If index.json were rebuilt with Workers AI (cls), vs ask.py");
  reportRetrieval(compareRetrieval(waIndex, (i) => wa.query_cls.vectors[i]));
} else {
  console.log("\nD. Skipped: some passages could not be embedded.");
}

// Per-question table
console.log("\nPer question: cosine (cls), cosine (mean)");
cases.forEach((c, i) => {
  console.log(`  ${cos.cls[i].toFixed(4)}  ${cos.mean[i].toFixed(4)}  ${c.question}`);
});
