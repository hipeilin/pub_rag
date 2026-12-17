/**
 * retrieval.js: the retrieval logic of ask.py, ported to JavaScript.
 *
 * This file mirrors ask.py function by function and must give the same passages for the
 * same question. demo/parity/parity_test.mjs checks that. If you change anything here,
 * or in ask.py, run the parity test again.
 *
 * Usage:
 *   const index = loadIndex(JSON.parse(indexJson));   // index.json, built by build_index.py
 *   const result = search(index, queryEmbedding, question);
 *   // result.passages, result.bestSimilarity, result.offTopic
 *
 * queryEmbedding must be the normalized bge-small embedding of QUERY_INSTRUCTION + question,
 * exactly as ask.py computes it.
 *
 * Notes on matching Python exactly:
 * - Scores are rounded to float32, because ask.py computes them in float32 numpy arrays.
 * - Ties are broken the way Python does: RRF ties and paper order keep insertion order
 *   (Counter.most_common and sorted() are stable); ties in the score sorts keep chunk order.
 * - Python's \b, \d and \s follow Unicode, JavaScript's don't, so the patterns below spell
 *   out Unicode word boundaries.
 */

// ---------------------------------------------------------------- constants (same as ask.py)

export const DEFAULT_K = 8;              // passages sent to the model
export const DEFAULT_PER_PAPER = 3;      // max passages from one paper; 0 = no limit
export const DEFAULT_MIN_SCORE = 0.55;   // best embedding similarity below this = off-topic
export const RRF_K = 60;                 // standard constant for reciprocal rank fusion
export const CANDIDATES = 40;            // how many top results each search method contributes
export const DEFAULT_OVERVIEW_MAX = 2;   // max passages from overview sections; 0 = no limit
export const FANOUT_PER_PAPER = 3;       // broad questions: passages taken from each relevant paper
export const RELEVANCE_MARGIN = 0.10;    // broad questions: relative relevance check per paper

export const OVERVIEW_SECTIONS = new Set(["front matter", "abstract", "introduction", "related work",
  "conclusion", "conclusions", "discussion & conclusions"]);

// bge models expect this instruction in front of queries (not in front of passages).
export const QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: ";

// Python's \b with a Unicode str pattern: a boundary between a word character
// (letter, number or underscore) and a non-word character.
const W = "[\\p{L}\\p{N}_]";
const B0 = `(?<!${W})`;   // \b in front of a word
const B1 = `(?!${W})`;    // \b after a word

// Phrases showing that a question asks about several or all papers: either a question about a
// named system that also asks about the other papers, or a general question about the research
// as a whole ("these tools", "this work"). Same as ask.py's BROAD_RE.
export const BROAD_RE = new RegExp(
  `${B0}(other|all|each|every|remaining|both)${B1}[^?]*${B0}papers?${B1}` +
  `|${B0}across${B1}[^?]*${B0}papers?${B1}|${B0}the (rest|others)${B1}|${B0}the papers${B1}` +
  `|${B0}which (of the )?papers${B1}` +
  `|${B0}(these|those|your) (papers|studies|tools|systems|projects)${B1}` +
  `|${B0}(this|your) (research|work)${B1}`, "iu");

const PAPER_WORD_RE = new RegExp(`${B0}papers?${B1}`, "iu");

// ---------------------------------------------------------------- keyword search

// Common words that carry no topic, so they don't steer keyword search.
export const STOPWORDS = new Set(`a about an and are as at be between by can could did do does for from had has
have how i in into is it its of on or should that the their them these they this to was were what
when where which who why will with would you your`.split(/\s+/));

/** Very light stemming so "cluster", "clusters" and "clustering" match. Same as ask.stem. */
export function stem(word) {
  if (word.length <= 4) return word;
  for (const suffix of ["ations", "ation", "ings", "ing", "ed"]) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 4) {
      return word.slice(0, -suffix.length);
    }
  }
  if (word.endsWith("ies") && word.length > 5) return word.slice(0, -3) + "y";
  if (["sses", "shes", "ches", "xes"].some((s) => word.endsWith(s))) {
    return word.slice(0, -2);                 // processes -> process, matches -> match
  }
  if (word.endsWith("s") && !["ss", "us", "is"].some((s) => word.endsWith(s))) {
    word = word.slice(0, -1);                 // techniques -> technique; process stays
  }
  return word.endsWith("e") && word.length > 5 ? word.slice(0, -1) : word;
}

/** Lowercase words and numbers, without stopwords, stemmed. Same as ask.tokenize. */
export function tokenize(text) {
  const words = text.toLowerCase().match(/[a-z0-9]+/g) || [];
  return words.filter((w) => !STOPWORDS.has(w)).map(stem);
}

function countTokens(tokens) {
  const counts = new Map();
  for (const t of tokens) counts.set(t, (counts.get(t) || 0) + 1);
  return counts;
}

/** Minimal Okapi BM25. Same as ask.BM25. */
export class BM25 {
  constructor(docs, k1 = 1.5, b = 0.75) {
    this.k1 = k1;
    this.b = b;
    this.docs = docs.map((d) => countTokens(tokenize(d)));
    this.lengths = this.docs.map((d) => [...d.values()].reduce((a, v) => a + v, 0));
    this.avgLen = this.lengths.reduce((a, v) => a + v, 0) / Math.max(this.lengths.length, 1);
    const df = new Map();
    for (const d of this.docs) for (const term of d.keys()) df.set(term, (df.get(term) || 0) + 1);
    const n = this.docs.length;
    this.idf = new Map();
    for (const [t, f] of df) this.idf.set(t, Math.log(1 + (n - f + 0.5) / (f + 0.5)));
  }

  /** BM25 score of every document; a Float32Array like ask.py's numpy array. */
  scores(query) {
    const terms = tokenize(query).filter((t) => this.idf.has(t));   // duplicates count twice
    const out = new Float32Array(this.docs.length);
    const { k1, b, avgLen } = this;
    for (let i = 0; i < this.docs.length; i++) {
      const doc = this.docs[i];
      const length = this.lengths[i];
      let s = 0.0;
      for (const t of terms) {
        const f = doc.get(t) || 0;
        if (f) s += this.idf.get(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avgLen));
      }
      out[i] = s;                               // rounded to float32, as in ask.py
    }
    return out;
  }
}

// ---------------------------------------------------------------- index

/**
 * Prepare index.json (already parsed) for searching. Same as ask._load_index.
 * Returns { model, chunks, matrix, dim, bm25, names, overview }.
 */
export function loadIndex(data) {
  const chunks = data.chunks;
  if (!chunks || !chunks.length || !("embedding" in chunks[0])) {
    throw new Error("index.json has no embeddings. Run build_index.py without --no-embed.");
  }
  const dim = chunks[0].embedding.length;
  const matrix = new Float32Array(chunks.length * dim);
  chunks.forEach((c, i) => matrix.set(c.embedding, i * dim));
  // The system name is added so keyword search knows which paper a chunk is from.
  // Generated chunk contexts are searched too, but not shown to the model.
  const bm25 = new BM25(chunks.map((c) =>
    `${c.system ?? ""} ${c.section} ${c.context ?? ""} ${c.text}`));
  // Names a question can use for each paper: its system name plus any aliases.
  let papers = data.papers && Object.keys(data.papers).length ? data.papers : null;
  if (!papers) {
    papers = {};
    for (const c of chunks) papers[c.paper] = { system: c.system ?? "", aliases: [] };
  }
  const names = new Map();
  for (const [title, info] of Object.entries(papers)) {
    names.set(title, [info.system ?? "", ...(info.aliases ?? [])].filter((n) => n));
  }
  const overview = chunks.map((c) => isOverview(c.section));
  return { model: data.model, chunks, matrix, dim, bm25, names, overview };
}

/** Cosine similarity of every chunk to the (normalized) query embedding, as float32. */
export function embeddingScores(index, queryEmbedding) {
  const { matrix, dim, chunks } = index;
  if (queryEmbedding.length !== dim) {
    throw new Error(`query embedding has ${queryEmbedding.length} dimensions, index has ${dim}`);
  }
  const q = Float32Array.from(queryEmbedding);
  const out = new Float32Array(chunks.length);
  for (let i = 0; i < chunks.length; i++) {
    let s = 0.0;
    const off = i * dim;
    for (let d = 0; d < dim; d++) s += matrix[off + d] * q[d];
    out[i] = s;
  }
  return out;
}

// ---------------------------------------------------------------- retrieval

function escapeRegExp(s) {
  // Only syntax characters: other escapes such as \- are errors in a Unicode ("u") regex.
  return s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
}

/**
 * Position of a whole-word, case-insensitive match of name in text, or -1.
 * "reVISID" does not count as a match for "VISID". Same as ask.find_name.
 */
export function findName(name, text) {
  const re = new RegExp(`(?<![a-z0-9])${escapeRegExp(name.toLowerCase())}(?![a-z0-9])`, "u");
  const m = re.exec(text.toLowerCase());
  return m ? m.index : -1;
}

/** Titles of the papers whose system name or alias the question mentions, in order of first mention. */
export function mentionedPapers(question, names) {
  const found = [];
  for (const [title, ns] of names) {
    const positions = ns.map((n) => findName(n, question)).filter((p) => p >= 0);
    if (positions.length) found.push([Math.min(...positions), title]);
  }
  // Python sorts the (position, title) tuples: by position, then by title.
  found.sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  return found.map(([, title]) => title);
}

/** True for abstract, introduction, related work, conclusion and similar sections. */
export function isOverview(section) {
  let top = section.split(" > ")[0];
  top = top.replace(/^([IVX]+|\p{Nd}+)\.?\s+/u, "").trim().toLowerCase();
  return OVERVIEW_SECTIONS.has(top);
}

/** Indices in pool, sorted by score, highest first; ties keep their order in pool. */
function sortDesc(pool, score) {
  return pool.map((i, pos) => [i, pos])
    .sort((a, b) => score[b[0]] - score[a[0]] || a[1] - b[1])
    .map(([i]) => i);
}

function allIndices(n) {
  return Array.from({ length: n }, (_, i) => i);
}

/** Order chunk indices by relevance. With allowed, rank only those chunks. Same as ask.rank. */
export function rank(emb, kw, mode, allowed = null) {
  const pool = allowed === null ? allIndices(emb.length) : allowed;
  const embOrder = sortDesc(pool, emb);
  if (mode === "embedding") return embOrder;
  const kwOrder = sortDesc(pool, kw);
  const embRanking = embOrder.slice(0, CANDIDATES);
  // Chunks with no keyword overlap at all get no keyword vote.
  const kwRanking = kwOrder.slice(0, CANDIDATES).filter((i) => kw[i] > 0);
  const fused = new Map();                     // insertion order, like Python's Counter
  for (const ranking of [embRanking, kwRanking]) {
    ranking.forEach((i, r) => fused.set(i, (fused.get(i) || 0) + 1.0 / (RRF_K + r + 1)));
  }
  // Counter.most_common(): highest first, ties in insertion order (stable sort).
  const fusedOrder = [...fused.entries()].sort((a, b) => b[1] - a[1]).map(([i]) => i);
  // Chunks outside both candidate lists come last, in embedding order.
  const rest = embOrder.filter((i) => !fused.has(i));
  return fusedOrder.concat(rest);
}

/**
 * Papers that plausibly contain something relevant, best first. Same as ask.relevant_papers.
 *
 * A paper qualifies if its best passage is within RELEVANCE_MARGIN of the best passage
 * overall (embedding similarity), or if its best keyword score is at least half the best
 * keyword score overall.
 */
export function relevantPapers(emb, kw, chunks) {
  const bestEmb = new Map();
  const bestKw = new Map();
  chunks.forEach((c, i) => {
    const p = c.paper;
    bestEmb.set(p, Math.max(bestEmb.has(p) ? bestEmb.get(p) : -1.0, emb[i]));
    bestKw.set(p, Math.max(bestKw.has(p) ? bestKw.get(p) : 0.0, kw[i]));
  });
  const topEmb = Math.max(...bestEmb.values());
  const topKw = Math.max(...bestKw.values());
  const keep = [...bestEmb.keys()].filter((p) =>
    bestEmb.get(p) >= topEmb - RELEVANCE_MARGIN || (topKw > 0 && bestKw.get(p) >= 0.5 * topKw));
  return keep.sort((a, b) => bestEmb.get(b) - bestEmb.get(a));   // stable, like sorted()
}

/**
 * Broad questions: search each relevant paper on its own and take its best passages.
 * At most one passage per paper may come from an overview section. Same as ask.fanout.
 */
export function fanout(emb, kw, chunks, overviewFlags, mode) {
  const picked = [];
  for (const paper of relevantPapers(emb, kw, chunks)) {
    const own = [];
    chunks.forEach((c, i) => { if (c.paper === paper) own.push(i); });
    let taken = 0;
    let overview = 0;
    for (const i of rank(emb, kw, mode, own)) {
      if (taken === FANOUT_PER_PAPER) break;
      const ov = overviewFlags[i];
      if (ov && overview >= 1) continue;
      picked.push(i);
      taken += 1;
      overview += ov ? 1 : 0;
    }
  }
  return picked;
}

function toPassages(index, emb, kw, picked) {
  return picked.map((i) => {
    const c = index.chunks[i];
    return {
      id: c.id ?? "", paper: c.paper ?? "", system: c.system ?? "",
      section: c.section ?? "", text: c.text ?? "",
      score: emb[i], bm25: kw[i],
    };
  });
}

/**
 * The k best chunks for the question, from precomputed scores. Same as ask.retrieve
 * (which computes the scores itself); the options have the same defaults:
 *   k, mode ("hybrid" | "embedding"), perPaper, split, overviewMax, broadFanout.
 * emb: embedding similarity per chunk; kw: BM25 score per chunk.
 */
export function retrieveFromScores(index, emb, kw, question, options = {}) {
  const {
    k = DEFAULT_K, mode = "hybrid", perPaper = DEFAULT_PER_PAPER, split = true,
    overviewMax = DEFAULT_OVERVIEW_MAX, broadFanout = true,
  } = options;
  const { chunks, names, overview: overviewFlags } = index;

  const picked = [];
  const per = new Map();
  let overview = 0;

  function take(i, cap) {
    const paper = chunks[i].paper;
    const ov = overviewFlags[i];
    if (picked.includes(i) || (cap && (per.get(paper) || 0) >= cap)
        || (ov && overviewMax && overview >= overviewMax)) {
      return false;
    }
    picked.push(i);
    per.set(paper, (per.get(paper) || 0) + 1);
    overview += ov ? 1 : 0;
    return true;
  }

  const isBroad = BROAD_RE.test(question);
  if (broadFanout && isBroad) {
    return toPassages(index, emb, kw, fanout(emb, kw, chunks, overviewFlags, mode));
  }

  const named = split ? mentionedPapers(question, names) : [];
  const broad = named.length > 0 && isBroad;
  let quota = 0;
  if (named.length) {
    quota = (broad && perPaper) ? perPaper : Math.max(1, Math.ceil(k * 0.75 / named.length));
    for (const title of named) {
      const own = [];
      chunks.forEach((c, i) => { if (c.paper === title) own.push(i); });
      const otherNames = named.filter((t) => t !== title).flatMap((t) => names.get(t) ?? []);
      const cross = own.filter((i) => otherNames.some((n) => findName(n, chunks[i].text) >= 0));
      let taken = 0;
      if (cross.length) {
        for (const i of rank(emb, kw, mode, cross).slice(0, 2)) taken += take(i, 0) ? 1 : 0;
      }
      for (const i of rank(emb, kw, mode, own)) {
        if (taken >= quota || picked.length === k) break;
        taken += take(i, 0) ? 1 : 0;
      }
    }
  }

  for (const i of rank(emb, kw, mode)) {
    if (picked.length === k) break;
    if (named.includes(chunks[i].paper)) {
      take(i, broad ? quota : 0);   // named papers: uncapped unless the question is broad
    } else {
      take(i, perPaper);
    }
  }
  return toPassages(index, emb, kw, picked);
}

/** Embedding and BM25 scores for a question. queryEmbedding: of QUERY_INSTRUCTION + question. */
export function questionScores(index, queryEmbedding, question) {
  return { emb: embeddingScores(index, queryEmbedding), kw: index.bm25.scores(question) };
}

/** Same as ask.retrieve, given the query embedding. */
export function retrieve(index, queryEmbedding, question, options = {}) {
  const { emb, kw } = questionScores(index, queryEmbedding, question);
  return retrieveFromScores(index, emb, kw, question, options);
}

/**
 * True if the question explicitly points at the papers: a system name or alias, broad
 * phrasing ("the papers"), or the word "paper" itself. Same as ask.refers_to_papers.
 */
export function refersToPapers(index, question) {
  return mentionedPapers(question, index.names).length > 0 || BROAD_RE.test(question)
    || PAPER_WORD_RE.test(question);
}

/** Off-topic check of ask.answer: best similarity below minScore, and no reference to the papers. */
export function isOffTopic(index, bestSimilarity, question, minScore = DEFAULT_MIN_SCORE) {
  return Boolean(minScore && bestSimilarity < minScore && !refersToPapers(index, question));
}

/**
 * Everything ask.answer does before calling the model: retrieval, best similarity and the
 * off-topic decision. Off-topic questions must be answered without calling the model.
 */
export function search(index, queryEmbedding, question, options = {}) {
  const { emb, kw } = questionScores(index, queryEmbedding, question);
  const passages = retrieveFromScores(index, emb, kw, question, options);
  let best = -Infinity;
  for (const v of emb) if (v > best) best = v;
  const minScore = options.minScore ?? DEFAULT_MIN_SCORE;
  return { passages, bestSimilarity: best, offTopic: isOffTopic(index, best, question, minScore) };
}
