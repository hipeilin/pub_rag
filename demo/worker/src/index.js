/**
 * index.js: the Worker's entry point (Cloudflare only; the logic is in handler.js).
 *
 * The index is parsed and prepared when the Worker starts, not per request: startup has its
 * own time limit (1 s), while each request on the Free plan may use only 10 ms of CPU.
 */

import Anthropic from "@anthropic-ai/sdk";
import { DurableObject } from "cloudflare:workers";

import indexData from "../../../index.json";
import { createHandler } from "./handler.js";
import { UsageCounter } from "./limits.js";
import { loadIndex, search } from "./retrieval.js";

const index = loadIndex(indexData);

// A few searches at startup, so the first real question doesn't run on unoptimized code
// (a cold first search takes 7-9 ms, a warm one about 1 ms). Results are discarded.
{
  const probe = new Float32Array(index.dim).fill(1 / Math.sqrt(index.dim));
  for (const q of ["How does VISID cluster sequences?", "Which of the papers use eye-tracking?",
                   "What is the difference between VISID and reVISID?"]) {
    search(index, probe, q);
  }
}

const handle = createHandler({
  index,
  makeClient: (env) => new Anthropic({ apiKey: env.ANTHROPIC_API_KEY, timeout: 60_000 }),
});

export default {
  fetch: (request, env) => handle(request, env),
};

/** One instance ("global") counts all questions, for the rate limits and the daily cap. */
export class Limiter extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.counter = new UsageCounter(ctx.storage.sql);
  }

  check(visitor, limits, now) {
    return this.counter.check(visitor, limits, now);
  }
}
