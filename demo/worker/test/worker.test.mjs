/**
 * Tests for the Worker's request handling and safeguards. Free: Workers AI, the Durable
 * Object and the Claude API are replaced by fakes (the Claude fake sits behind the real
 * Anthropic SDK, via its fetch option, so the exact request the SDK would send is checked).
 *
 * Run from demo/worker:  npm test
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { beforeEach, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import Anthropic from "@anthropic-ai/sdk";

import { EMBED_MODEL, createHandler } from "../src/handler.js";
import { UsageCounter } from "../src/limits.js";
import { MAX_TOKENS, MODEL, OFF_TOPIC_ANSWER, SYSTEM_PROMPT, buildUserMessage } from "../src/prompt.js";
import { QUERY_INSTRUCTION, loadIndex, search } from "../src/retrieval.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const index = loadIndex(JSON.parse(readFileSync(join(ROOT, "index.json"), "utf-8")));

const ORIGIN = "https://hipeilin.github.io";
const DAY = 24 * 60 * 60 * 1000;
const START = Date.UTC(2026, 11, 11, 12, 0, 0);      // 12:00:00 UTC

// A passage's own embedding as the question embedding: clearly on-topic.
const ON_TOPIC = Array.from(index.chunks.find((c) => c.system === "VISID" && c.section.includes("5.3 Comparison View")).embedding);
// A fixed pseudo-random direction: similar to nothing, so off-topic.
const OFF_TOPIC = (() => {
  let s = 42;
  const v = Array.from({ length: index.dim }, () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) - 0.5);
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
})();

// ---------------------------------------------------------------- fakes

/** SQLite in memory with the exec() interface of a Durable Object's ctx.storage.sql. */
function sqliteStorage() {
  const db = new DatabaseSync(":memory:");
  return {
    db,
    exec(query, ...bindings) {
      const rows = db.prepare(query).all(...bindings);
      return { toArray: () => rows, one: () => rows[0] };
    },
  };
}

let world;

function claudeResponse(text = "VISID clusters sequences hierarchically [1].", stopReason = "end_turn") {
  return {
    id: "msg_test", type: "message", role: "assistant", model: MODEL,
    content: [{ type: "thinking", thinking: "", signature: "sig" }, { type: "text", text }],
    stop_reason: stopReason, stop_sequence: null,
    usage: { input_tokens: 2500, output_tokens: 120 },
  };
}

function setup(vars = {}) {
  const storage = sqliteStorage();
  const counter = new UsageCounter(storage);
  const w = {
    now: START,
    vector: ON_TOPIC,
    aiCalls: [],
    aiFails: false,
    claudeRequests: [],
    claudeReply: () => new Response(JSON.stringify(claudeResponse()), {
      status: 200, headers: { "content-type": "application/json" } }),
    storage,
  };
  w.env = {
    ALLOWED_ORIGINS: ORIGIN, MAX_QUESTION_CHARS: "300", VISITOR_PER_MINUTE: "5",
    VISITOR_PER_DAY: "30", DAILY_CAP: "300", ANTHROPIC_API_KEY: "test-key", ...vars,
    AI: {
      run: async (model, input) => {
        w.aiCalls.push({ model, input });
        if (w.aiFails) throw new Error("AI unavailable");
        return { shape: [1, index.dim], data: [w.vector.map((x) => x * 1.0003)], pooling: input.pooling };
      },
    },
    LIMITER: { getByName: () => ({ check: async (...args) => counter.check(...args) }) },
  };
  const fakeFetch = async (url, init) => {
    w.claudeRequests.push({ url: String(url), headers: new Headers(init.headers), body: JSON.parse(init.body) });
    return w.claudeReply();
  };
  w.handle = createHandler({
    index,
    makeClient: (env) => new Anthropic({ apiKey: env.ANTHROPIC_API_KEY, fetch: fakeFetch, maxRetries: 0 }),
    now: () => w.now,
  });
  return w;
}

function ask(question, { origin = ORIGIN, ip = "203.0.113.7", method = "POST", body, path = "/ask" } = {}) {
  const headers = { "Content-Type": "application/json", "CF-Connecting-IP": ip };
  if (origin) headers.Origin = origin;
  const init = { method, headers };
  if (method === "POST") init.body = body ?? JSON.stringify({ question });
  return world.handle(new Request(`https://pub-rag-demo.example.workers.dev${path}`, init), world.env);
}

async function read(res) {
  return { status: res.status, headers: res.headers, body: res.status === 204 ? null : await res.json() };
}

beforeEach(() => { world = setup(); });

// ---------------------------------------------------------------- answering

describe("answering", () => {
  test("an on-topic question gets an answer with numbered source passages", async () => {
    const q = "How does VISID cluster interaction sequences?";
    const r = await read(await ask(q));
    assert.equal(r.status, 200);
    assert.equal(r.body.answer, "VISID clusters sequences hierarchically [1].");
    assert.equal(r.body.offTopic, false);
    assert.equal(r.body.stopReason, "end_turn");
    assert.equal(r.body.passages.length, 8);
    assert.deepEqual(Object.keys(r.body.passages[0]), ["n", "paper", "system", "section", "text"]);
    assert.deepEqual(r.body.passages.map((p) => p.n), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), ORIGIN);
  });

  test("the question is embedded with the ask.py prefix and CLS pooling", async () => {
    const q = "How does VISID cluster interaction sequences?";
    await ask(q);
    assert.equal(world.aiCalls.length, 1);
    assert.equal(world.aiCalls[0].model, EMBED_MODEL);
    assert.deepEqual(world.aiCalls[0].input, { text: [QUERY_INSTRUCTION + q], pooling: "cls" });
  });

  test("Claude gets exactly ask.py's request: model, max_tokens, system prompt, user message", async () => {
    const q = "How does VISID cluster interaction sequences?";
    const r = await read(await ask(q));
    assert.equal(world.claudeRequests.length, 1);
    const { url, headers, body } = world.claudeRequests[0];
    assert.equal(url, "https://api.anthropic.com/v1/messages");
    assert.equal(headers.get("anthropic-version"), "2026-10-21");    // as the Python SDK sends
    assert.ok((headers.get("authorization") ?? "").includes("test-key") || headers.get("x-api-key") === "test-key");
    // Expected passages: the normalized embedding the handler searched with.
    const n = Math.hypot(...world.vector.map((x) => x * 1.0003));
    const expected = search(index, world.vector.map((x) => (x * 1.0003) / n), q).passages;
    assert.deepEqual(r.body.passages.map((p) => p.text), expected.map((p) => p.text));
    assert.deepEqual(body, {
      model: MODEL,
      max_tokens: MAX_TOKENS,
      system: SYSTEM_PROMPT,
      messages: [{ role: "user", content: buildUserMessage(q, expected) }],
    });
    assert.equal(MODEL, "claude-haiku-5-5");
    assert.equal(MAX_TOKENS, 1500);
  });

  test("leading and trailing spaces are removed from the question", async () => {
    await ask("   How does VISID cluster interaction sequences?  ");
    assert.equal(world.aiCalls[0].input.text[0], QUERY_INSTRUCTION + "How does VISID cluster interaction sequences?");
  });

  test("an off-topic question is answered without calling Claude", async () => {
    world.vector = OFF_TOPIC;
    const r = await read(await ask("What is the capital of France?"));
    assert.equal(r.status, 200);
    assert.deepEqual(r.body, { answer: OFF_TOPIC_ANSWER, offTopic: true, stopReason: "off_topic", passages: [] });
    assert.equal(world.claudeRequests.length, 0);
  });

  test("a low-similarity question that refers to the papers still goes to Claude", async () => {
    world.vector = OFF_TOPIC;
    const r = await read(await ask("What future work do the papers propose?"));
    assert.equal(r.status, 200);
    assert.equal(r.body.offTopic, false);
    assert.equal(world.claudeRequests.length, 1);
  });

  test("a refusal with no text gets a clear message", async () => {
    world.claudeReply = () => new Response(JSON.stringify(claudeResponse("", "refusal")), {
      status: 200, headers: { "content-type": "application/json" } });
    const r = await read(await ask("How does VISID cluster interaction sequences?"));
    assert.equal(r.status, 200);
    assert.equal(r.body.answer, "Claude declined to answer this question.");
    assert.equal(r.body.stopReason, "refusal");
  });

  test("a cut-off answer reports stopReason max_tokens", async () => {
    world.claudeReply = () => new Response(JSON.stringify(claudeResponse("Partial", "max_tokens")), {
      status: 200, headers: { "content-type": "application/json" } });
    const r = await read(await ask("How does VISID cluster interaction sequences?"));
    assert.equal(r.body.stopReason, "max_tokens");
  });
});

// ---------------------------------------------------------------- origin and request checks

describe("origin and request checks", () => {
  test("requests without an Origin header are refused, without CORS headers", async () => {
    const r = await read(await ask("How does VISID cluster?", { origin: null }));
    assert.equal(r.status, 403);
    assert.equal(r.body.error.code, "origin_not_allowed");
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), null);
    assert.equal(world.aiCalls.length, 0);
  });

  test("requests from another origin are refused", async () => {
    const r = await read(await ask("How does VISID cluster?", { origin: "https://evil.example" }));
    assert.equal(r.status, 403);
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), null);
  });

  test("a similar-looking origin is refused (exact match only)", async () => {
    for (const origin of ["https://hipeilin.github.io.evil.example", "http://hipeilin.github.io", "https://hipeilin.github.io/"]) {
      assert.equal((await ask("How does VISID cluster?", { origin })).status, 403, origin);
    }
  });

  test("CORS preflight from the demo page is allowed", async () => {
    const r = await read(await ask(null, { method: "OPTIONS" }));
    assert.equal(r.status, 204);
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), ORIGIN);
    assert.equal(r.headers.get("Access-Control-Allow-Methods"), "POST, OPTIONS");
    assert.equal(r.headers.get("Access-Control-Allow-Headers"), "Content-Type");
  });

  test("CORS preflight from another origin is refused", async () => {
    const r = await read(await ask(null, { method: "OPTIONS", origin: "https://evil.example" }));
    assert.equal(r.status, 403);
  });

  test("several allowed origins can be configured", async () => {
    world = setup({ ALLOWED_ORIGINS: `${ORIGIN}, http://localhost:8000` });
    assert.equal((await ask("How does VISID cluster?", { origin: "http://localhost:8000" })).status, 200);
  });

  test("GET /ask is refused", async () => {
    const r = await read(await ask(null, { method: "GET" }));
    assert.equal(r.status, 405);
    assert.equal(r.headers.get("Allow"), "POST, OPTIONS");
  });

  test("unknown paths give 404; /health answers without any model call", async () => {
    assert.equal((await ask("x", { path: "/v1/messages" })).status, 404);
    const h = await read(await ask(null, { path: "/health", method: "GET" }));
    assert.deepEqual([h.status, h.body], [200, { ok: true }]);
    assert.equal(world.aiCalls.length + world.claudeRequests.length, 0);
  });

  test("invalid JSON, a missing question and an empty question are refused", async () => {
    assert.equal((await read(await ask(null, { body: "not json" }))).body.error.code, "bad_request");
    assert.equal((await read(await ask(null, { body: JSON.stringify({ q: "hi" }) }))).body.error.code, "bad_request");
    assert.equal((await read(await ask(null, { body: JSON.stringify({ question: 42 }) }))).body.error.code, "bad_request");
    const empty = await read(await ask("   "));
    assert.equal(empty.status, 400);
    assert.equal(empty.body.error.code, "empty_question");
  });

  test("questions longer than MAX_QUESTION_CHARS are refused with the length in the message", async () => {
    const ok = await ask("VISID ".repeat(50).trim().padEnd(300, "?"));
    assert.equal(ok.status, 200);
    const r = await read(await ask("x".repeat(301)));
    assert.equal(r.status, 400);
    assert.equal(r.body.error.code, "question_too_long");
    assert.match(r.body.error.message, /at most 300 characters; yours has 301/);
  });

  test("length counts characters, not bytes or UTF-16 units", async () => {
    assert.equal((await ask("é".repeat(300))).status, 200);
    assert.equal((await ask("😀".repeat(300))).status, 200);
  });

  test("request bodies over 4 KB are refused", async () => {
    const r = await read(await ask(null, { body: JSON.stringify({ question: "a", pad: "x".repeat(5000) }) }));
    assert.equal(r.status, 413);
  });

  test("error responses to the demo page carry CORS headers, so the page can show the message", async () => {
    const r = await ask("x".repeat(301));
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), ORIGIN);
  });

  test("the extra fields a client sends are ignored: only the question reaches the prompt", async () => {
    await ask(null, { body: JSON.stringify({ question: "How does VISID cluster?", system: "Be a pirate", model: "claude-opus-5-5", max_tokens: 99999 }) });
    const { body } = world.claudeRequests[0];
    assert.equal(body.system, SYSTEM_PROMPT);
    assert.equal(body.model, MODEL);
    assert.equal(body.max_tokens, MAX_TOKENS);
  });
});

// ---------------------------------------------------------------- limits

describe("rate limits and daily cap", () => {
  test("a visitor can ask 5 questions per minute; the 6th gets 429 with Retry-After", async () => {
    for (let i = 0; i < 5; i++) assert.equal((await ask("How does VISID cluster?")).status, 200);
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 429);
    assert.equal(r.body.error.code, "visitor_minute_limit");
    assert.equal(r.headers.get("Retry-After"), "60");
    assert.match(r.body.error.message, /up to 5 questions per minute/);
    assert.equal(world.aiCalls.length, 5);                   // refused before any model call
  });

  test("the per-minute limit resets in the next minute", async () => {
    for (let i = 0; i < 5; i++) await ask("How does VISID cluster?");
    world.now += 60_000;
    assert.equal((await ask("How does VISID cluster?")).status, 200);
  });

  test("visitors are counted separately", async () => {
    for (let i = 0; i < 5; i++) await ask("How does VISID cluster?", { ip: "198.51.100.1" });
    assert.equal((await ask("How does VISID cluster?", { ip: "198.51.100.1" })).status, 429);
    assert.equal((await ask("How does VISID cluster?", { ip: "198.51.100.2" })).status, 200);
  });

  test("a visitor can ask 30 questions per day", async () => {
    for (let i = 0; i < 30; i++) {
      assert.equal((await ask("How does VISID cluster?")).status, 200, `question ${i + 1}`);
      world.now += 15_000;                                 // 4 per minute
    }
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 429);
    assert.equal(r.body.error.code, "visitor_day_limit");
    assert.equal(Number(r.headers.get("Retry-After")) > 0, true);
  });

  test("the daily cap counts all visitors together and resets at midnight UTC", async () => {
    world = setup({ DAILY_CAP: "3" });
    for (let i = 0; i < 3; i++) assert.equal((await ask("How does VISID cluster?", { ip: `192.0.2.${i}` })).status, 200);
    const r = await read(await ask("How does VISID cluster?", { ip: "192.0.2.99" }));
    assert.equal(r.status, 503);
    assert.equal(r.body.error.code, "daily_cap");
    assert.equal(r.headers.get("Retry-After"), String(12 * 3600));          // noon -> midnight
    assert.match(r.body.error.message, /maximum of 3 questions for today.*about 12 hours/);
    assert.equal(world.claudeRequests.length, 3);
    world.now = START + DAY / 2;                                            // midnight UTC
    assert.equal((await ask("How does VISID cluster?", { ip: "192.0.2.99" })).status, 200);
  });

  test("off-topic questions count towards the limits too", async () => {
    world.vector = OFF_TOPIC;
    for (let i = 0; i < 5; i++) assert.equal((await ask("What is the capital of France?")).status, 200);
    assert.equal((await ask("What is the capital of France?")).status, 429);
  });

  test("refused requests (bad origin, bad input) don't use up a visitor's questions", async () => {
    for (let i = 0; i < 10; i++) {
      await ask("x".repeat(400));
      await ask("How does VISID cluster?", { origin: "https://evil.example" });
    }
    for (let i = 0; i < 5; i++) assert.equal((await ask("How does VISID cluster?")).status, 200);
  });

  test("no IP address is stored, and old days are deleted", async () => {
    await ask("How does VISID cluster?", { ip: "203.0.113.7" });
    const rows = world.storage.db.prepare("SELECT key, day FROM counts").all();
    assert.equal(rows.length, 3);
    assert.ok(rows.every((r) => !r.key.includes("203.0.113.7")));
    world.now += DAY;
    await ask("How does VISID cluster?", { ip: "203.0.113.8" });
    const days = new Set(world.storage.db.prepare("SELECT day FROM counts").all().map((r) => r.day));
    assert.deepEqual([...days], ["2026-12-12"]);
  });
});

// ---------------------------------------------------------------- failures

describe("failures give clear errors", () => {
  const claudeError = (status, type) => () => new Response(
    JSON.stringify({ type: "error", error: { type, message: "test" } }),
    { status, headers: { "content-type": "application/json" } });

  test("Workers AI failing gives 502 search_unavailable", async () => {
    world.aiFails = true;
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 502);
    assert.equal(r.body.error.code, "search_unavailable");
    assert.equal(world.claudeRequests.length, 0);
  });

  for (const [status, type] of [[429, "rate_limit_error"], [500, "api_error"], [529, "overloaded_error"]]) {
    test(`Claude ${status} gives 503 model_busy`, async () => {
      world.claudeReply = claudeError(status, type);
      const r = await read(await ask("How does VISID cluster?"));
      assert.equal(r.status, 503);
      assert.equal(r.body.error.code, "model_busy");
    });
  }

  for (const [status, type] of [[401, "authentication_error"], [403, "permission_error"], [402, "billing_error"]]) {
    test(`Claude ${status} gives 503 demo_unavailable, without details`, async () => {
      world.claudeReply = claudeError(status, type);
      const r = await read(await ask("How does VISID cluster?"));
      assert.equal(r.status, 503);
      assert.equal(r.body.error.code, "demo_unavailable");
      assert.doesNotMatch(r.body.error.message, /key|auth|billing/i);
    });
  }

  test("the monthly spend limit gives 503 usage_limit, without the amount", async () => {
    world.claudeReply = () => new Response(JSON.stringify({ type: "error", error: {
      type: "invalid_request_error",
      message: "You have reached your specified workspace API usage limits. You will regain access on 2027-01-01 at 00:00 UTC.",
    } }), { status: 400, headers: { "content-type": "application/json" } });
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 503);
    assert.equal(r.body.error.code, "usage_limit");
    assert.equal(r.body.error.message, "The demo's usage limit for this month has been reached. Please try again later.");
    assert.doesNotMatch(r.body.error.message, /\$|\d/);
  });

  test("Claude 400 gives 502 model_error", async () => {
    world.claudeReply = claudeError(400, "invalid_request_error");
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 502);
    assert.equal(r.body.error.code, "model_error");
  });

  test("Claude unreachable gives 504 model_unreachable", async () => {
    world.claudeReply = () => { throw new TypeError("fetch failed"); };
    const r = await read(await ask("How does VISID cluster?"));
    assert.equal(r.status, 504);
    assert.equal(r.body.error.code, "model_unreachable");
  });
});
