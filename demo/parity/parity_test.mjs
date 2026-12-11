/**
 * parity_test.mjs: check that the JavaScript retrieval (demo/worker/src/retrieval.js) gives
 * the same passages as ask.py.
 *
 * Run the free Python export first, then this script (from the project folder):
 *     .venv/Scripts/python demo/parity/export_parity.py
 *     node demo/parity/parity_test.mjs
 *
 * Three layers of checks:
 *   1. Building blocks: overview sections, BM25 vocabulary, idf, lengths, tokenizer,
 *      name routing and broad-question detection.
 *   2. Selection logic: JavaScript retrieval run on Python's own scores. Must match exactly;
 *      a difference here is a bug in the port.
 *   3. End to end: JavaScript computes the scores itself from the query embedding, then
 *      retrieves and makes the off-topic decision, as the Worker will.
 * Layers 2 and 3 run every setup of eval_retrieval.py (full system and ablations).
 *
 * Exits with code 1 if anything differs.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import * as P from "../worker/src/prompt.js";
import * as R from "../worker/src/retrieval.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..", "..");

const index = R.loadIndex(JSON.parse(readFileSync(join(ROOT, "index.json"), "utf-8")));
const data = JSON.parse(readFileSync(join(HERE, "parity_cases.json"), "utf-8"));

let failures = 0;
function fail(msg) {
  failures += 1;
  console.log("  DIFF " + msg);
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// The "full" setup runs with no options at all, as the Worker calls it, so the port's own
// defaults are what gets tested. The ablation setups pass their settings explicitly.
function toOptions(name, cfg) {
  if (name === "full") return {};
  return { k: cfg.k, mode: cfg.mode, perPaper: cfg.per_paper, split: cfg.split,
           overviewMax: cfg.overview_max, broadFanout: cfg.broad_fanout };
}

// ---------------------------------------------------------------- 1. building blocks
console.log("1. Building blocks");
if (R.QUERY_INSTRUCTION !== data.query_instruction) fail("QUERY_INSTRUCTION differs");
for (const [name, value] of Object.entries(data.constants)) {
  if (R[name] !== value) fail(`constant ${name}: py ${value}, js ${R[name]}`);
}
if (!same([...R.OVERVIEW_SECTIONS].sort(), data.overview_sections)) fail("OVERVIEW_SECTIONS differ");
if (!same([...R.STOPWORDS].sort(), data.stopwords)) fail("STOPWORDS differ");
// The JavaScript BROAD_RE spells out Unicode word boundaries; turn them back into \b to compare.
const jsBroad = R.BROAD_RE.source.replaceAll("(?<![\\p{L}\\p{N}_])", "\\b").replaceAll("(?![\\p{L}\\p{N}_])", "\\b");
if (jsBroad !== data.broad_re) fail(`BROAD_RE differs:\n       py ${data.broad_re}\n       js ${jsBroad}`);
if (index.model !== data.model) fail(`model ${index.model} vs ${data.model}`);

const ix = data.index;
if (!same(index.chunks.map((c) => c.id), ix.chunk_ids)) fail("chunk order differs");
ix.is_overview.forEach((ov, i) => {
  if (index.overview[i] !== ov) fail(`is_overview(${JSON.stringify(index.chunks[i].section)}): py ${ov}, js ${index.overview[i]}`);
});

const pyIdf = new Map(Object.entries(ix.bm25_idf));
const jsIdf = index.bm25.idf;
const missing = [...pyIdf.keys()].filter((t) => !jsIdf.has(t));
const extra = [...jsIdf.keys()].filter((t) => !pyIdf.has(t));
if (missing.length) fail(`${missing.length} BM25 terms only in Python, e.g. ${missing.slice(0, 10).join(", ")}`);
if (extra.length) fail(`${extra.length} BM25 terms only in JavaScript, e.g. ${extra.slice(0, 10).join(", ")}`);
let idfExact = 0;
let idfMaxDiff = 0;
for (const [t, v] of pyIdf) {
  if (!jsIdf.has(t)) continue;
  const d = Math.abs(jsIdf.get(t) - v);
  if (d === 0) idfExact += 1;
  idfMaxDiff = Math.max(idfMaxDiff, d);
}
if (idfMaxDiff > 1e-12) fail(`idf differs by up to ${idfMaxDiff}`);
if (!same(index.bm25.lengths, ix.bm25_lengths)) fail("BM25 document lengths differ");
if (index.bm25.avgLen !== ix.bm25_avg_len) fail(`avg_len ${index.bm25.avgLen} vs ${ix.bm25_avg_len}`);
if (!same([...index.names.entries()], Object.entries(ix.names))) fail("paper names/aliases differ");
console.log(`  ${index.chunks.length} chunks, ${pyIdf.size} BM25 terms ` +
            `(${idfExact} idf values bit-identical, max difference ${idfMaxDiff})`);

for (const c of data.cases) {
  const q = c.question;
  if (!same(R.tokenize(q), c.tokens)) fail(`tokenize(${JSON.stringify(q)}): py ${c.tokens}, js ${R.tokenize(q)}`);
  const m = R.mentionedPapers(q, index.names);
  if (!same(m, c.mentioned)) fail(`mentioned_papers(${JSON.stringify(q)}) differs`);
  if (R.BROAD_RE.test(q) !== c.is_broad) fail(`BROAD_RE on ${JSON.stringify(q)}: py ${c.is_broad}`);
  if (R.refersToPapers(index, q) !== c.refers_to_papers) fail(`refers_to_papers(${JSON.stringify(q)}): py ${c.refers_to_papers}`);
}
const failuresAfter1 = failures;
console.log(failuresAfter1 ? `  ${failuresAfter1} differences` : "  all match");

// ---------------------------------------------------------------- helpers for 2 and 3
function explain(pyIds, jsIds, emb, kw) {
  const pos = pyIds.findIndex((id, i) => id !== jsIds[i]);
  const p = pos === -1 ? Math.min(pyIds.length, jsIds.length) : pos;
  const byId = new Map(index.chunks.map((ch, i) => [ch.id, i]));
  const desc = (id) => {
    if (id === undefined) return "(none)";
    const i = byId.get(id);
    return `${id} emb ${emb[i].toFixed(7)} kw ${kw[i].toFixed(5)} [${index.chunks[i].system || "ATC"}]`;
  };
  return `first difference at position ${p + 1}: py ${desc(pyIds[p])} | js ${desc(jsIds[p])}\n` +
         `       py ${pyIds.join(" ")}\n       js ${jsIds.join(" ")}`;
}

// ---------------------------------------------------------------- 2. selection logic
console.log("\n2. Selection logic on Python's scores");
const configNames = Object.keys(data.configs);
let compared2 = 0;
for (const c of data.cases) {
  const emb = Float32Array.from(c.emb);
  const kw = Float32Array.from(c.kw);
  for (const name of configNames) {
    const js = R.retrieveFromScores(index, emb, kw, c.question, toOptions(name, data.configs[name])).map((p) => p.id);
    const py = c.retrieved[name];
    compared2 += 1;
    if (!same(js, py)) fail(`[${name}] ${c.question}\n       ${explain(py, js, emb, kw)}`);
  }
}
const failures2 = failures - failuresAfter1;
console.log(`  ${compared2} retrievals (${data.cases.length} questions x ${configNames.length} setups): ` +
            (failures2 ? `${failures2} differ` : "all identical"));

// ---------------------------------------------------------------- 3. end to end
console.log("\n3. End to end from the query embedding");
let embMax = 0;
let kwMax = 0;
let compared3 = 0;
const before3 = failures;
for (const c of data.cases) {
  const { emb, kw } = R.questionScores(index, c.query_embedding, c.question);
  c.emb.forEach((v, i) => { embMax = Math.max(embMax, Math.abs(emb[i] - v)); });
  c.kw.forEach((v, i) => { kwMax = Math.max(kwMax, Math.abs(kw[i] - v)); });
  for (const name of configNames) {
    const js = R.retrieve(index, c.query_embedding, c.question, toOptions(name, data.configs[name])).map((p) => p.id);
    const py = c.retrieved[name];
    compared3 += 1;
    if (!same(js, py)) fail(`[${name}] ${c.question}\n       ${explain(py, js, emb, kw)}`);
  }
  const s = R.search(index, c.query_embedding, c.question);
  if (s.offTopic !== c.off_topic) {
    fail(`off-topic decision for ${JSON.stringify(c.question)}: py ${c.off_topic}, js ${s.offTopic} ` +
         `(best similarity py ${c.best_similarity}, js ${s.bestSimilarity})`);
  }
}
const failures3 = failures - before3;
console.log(`  score differences vs Python: embedding up to ${embMax.toExponential(2)}, BM25 up to ${kwMax.toExponential(2)}`);
console.log(`  ${compared3} retrievals and ${data.cases.length} off-topic decisions: ` +
            (failures3 ? `${failures3} differ` : "all identical"));
const offTopic = data.cases.filter((c) => c.off_topic).map((c) => c.question);
console.log(`  off-topic questions (${offTopic.length}): ${offTopic.join(" | ")}`);

// ---------------------------------------------------------------- 4. prompt
console.log("\n4. Prompt and generation settings (demo/worker/src/prompt.js)");
const before4 = failures;
const g = data.generation;
if (P.MODEL !== g.model) fail(`model: py ${g.model}, js ${P.MODEL}`);
if (P.MAX_TOKENS !== g.max_tokens) fail(`max_tokens: py ${g.max_tokens}, js ${P.MAX_TOKENS}`);
if (P.SYSTEM_PROMPT !== g.system_prompt) fail("SYSTEM_PROMPT differs");
if (P.OFF_TOPIC_ANSWER !== g.off_topic_answer) fail("OFF_TOPIC_ANSWER differs");
for (const c of data.cases) {
  const passages = R.search(index, c.query_embedding, c.question).passages;
  if (P.buildUserMessage(c.question, passages) !== c.user_message) {
    fail(`user message differs for ${JSON.stringify(c.question)}`);
  }
}
const failures4 = failures - before4;
console.log(`  model, max_tokens, system prompt, off-topic answer and ${data.cases.length} user messages: ` +
            (failures4 ? `${failures4} differ` : "all identical"));

console.log(`\n${failures ? `FAILED: ${failures} differences` : "PASSED: zero differences"}`);
process.exit(failures ? 1 : 0);
