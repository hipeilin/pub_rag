/**
 * handler.js: the Worker's request handling, separate from index.js so it can be tested in
 * Node with fakes (test/worker.test.mjs).
 *
 * POST /ask   {"question": "..."}  ->  {"answer", "offTopic", "stopReason", "passages": [...]}
 * GET  /health                     ->  {"ok": true}      (no model calls, not counted)
 *
 * The browser sends only the question. The Worker builds the whole prompt itself, with the
 * same retrieval, system prompt and settings as ask.py, so it can't be used as a general
 * proxy to Claude.
 *
 * Safeguards, in the order they are checked:
 *   1. Origin: only the demo page's origin (ALLOWED_ORIGINS) gets an answer and CORS headers.
 *      Browsers enforce this; other clients can fake the header, so the limits below are the
 *      real protection against abuse.
 *   2. Request size and question length (MAX_QUESTION_CHARS).
 *   3. Per-visitor rate limit (VISITOR_PER_MINUTE, VISITOR_PER_DAY) and a daily cap on all
 *      questions together (DAILY_CAP), counted in one Durable Object. Off-topic questions
 *      count too.
 * Every error is JSON: {"error": {"code": "...", "message": "..."}}, with a message meant
 * for the visitor.
 */

import {
  APIConnectionError, APIError, AuthenticationError, BadRequestError, InternalServerError,
  PaymentRequiredError, PermissionDeniedError, RateLimitError,
} from "@anthropic-ai/sdk";

import { MAX_TOKENS, MODEL, OFF_TOPIC_ANSWER, SYSTEM_PROMPT, buildUserMessage } from "./prompt.js";
import { QUERY_INSTRUCTION, search } from "./retrieval.js";
import { visitorId } from "./limits.js";

export const EMBED_MODEL = "@cf/baai/bge-small-en-v1.5";
const MAX_BODY_BYTES = 4096;

const DEFAULTS = {
  ALLOWED_ORIGINS: "https://hipeilin.github.io",
  MAX_QUESTION_CHARS: 300,
  VISITOR_PER_MINUTE: 5,
  VISITOR_PER_DAY: 30,
  DAILY_CAP: 300,
};

export function settings(env) {
  const int = (name) => {
    const v = Number.parseInt(env[name] ?? "", 10);
    return Number.isFinite(v) && v > 0 ? v : DEFAULTS[name];
  };
  return {
    origins: String(env.ALLOWED_ORIGINS ?? DEFAULTS.ALLOWED_ORIGINS).split(",").map((s) => s.trim()).filter(Boolean),
    maxChars: int("MAX_QUESTION_CHARS"),
    limits: { perMinute: int("VISITOR_PER_MINUTE"), perDay: int("VISITOR_PER_DAY"), dailyCap: int("DAILY_CAP") },
  };
}

class HttpError extends Error {
  constructor(status, code, message, headers = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.headers = headers;
  }
}

function json(body, status, headers) {
  return new Response(JSON.stringify(body), {
    status, headers: { "Content-Type": "application/json; charset=utf-8", ...headers },
  });
}

function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
    "Vary": "Origin",
  };
}

function log(event, fields = {}) {
  // Outcomes and token counts only; questions and IP addresses are not logged.
  console.log(JSON.stringify({ event, ...fields }));
}

function minutesText(seconds) {
  if (seconds < 90) return `${seconds} seconds`;
  const minutes = Math.round(seconds / 60);
  return minutes < 90 ? `${minutes} minutes` : `${Math.round(minutes / 60)} hours`;
}

async function readQuestion(request, maxChars) {
  const declared = Number(request.headers.get("Content-Length") || 0);
  if (declared > MAX_BODY_BYTES) throw new HttpError(413, "too_large", "The request is too large.");
  const raw = await request.text();
  if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) {
    throw new HttpError(413, "too_large", "The request is too large.");
  }
  let body;
  try {
    body = JSON.parse(raw);
  } catch {
    throw new HttpError(400, "bad_request", 'Send JSON like {"question": "..."}.');
  }
  if (!body || typeof body.question !== "string") {
    throw new HttpError(400, "bad_request", 'Send JSON like {"question": "..."}.');
  }
  const question = body.question.trim();
  if (!question) throw new HttpError(400, "empty_question", "Please type a question.");
  const length = [...question].length;
  if (length > maxChars) {
    throw new HttpError(400, "question_too_long",
      `Questions can be at most ${maxChars} characters; yours has ${length}.`);
  }
  return question;
}

function limitError(result) {
  const headers = { "Retry-After": String(result.retryAfter) };
  const wait = minutesText(result.retryAfter);
  if (result.reason === "daily_cap") {
    return new HttpError(503, "daily_cap",
      `The demo has answered its maximum of ${result.limit} questions for today. `
      + `It resets at midnight UTC, in about ${wait}.`, headers);
  }
  if (result.reason === "visitor_day") {
    return new HttpError(429, "visitor_day_limit",
      `You've asked ${result.limit} questions today, the most one visitor can ask per day. `
      + `You can ask again in about ${wait}.`, headers);
  }
  return new HttpError(429, "visitor_minute_limit",
    `You can ask up to ${result.limit} questions per minute. Please try again in ${wait}.`, headers);
}

async function embedQuestion(env, question) {
  let result;
  try {
    // CLS pooling matches the local model used for index.json; Workers AI defaults to mean.
    result = await env.AI.run(EMBED_MODEL, { text: [QUERY_INSTRUCTION + question], pooling: "cls" });
  } catch (e) {
    log("embed_error", { message: String(e?.message ?? e) });
    throw new HttpError(502, "search_unavailable", "Searching the papers failed. Please try again in a moment.");
  }
  const vector = result?.data?.[0];
  if (!Array.isArray(vector) && !ArrayBuffer.isView(vector)) {
    log("embed_error", { message: "no embedding in the response" });
    throw new HttpError(502, "search_unavailable", "Searching the papers failed. Please try again in a moment.");
  }
  // Workers AI vectors are close to, but not exactly, unit length; ask.py normalizes.
  const norm = Math.sqrt(Array.from(vector).reduce((a, x) => a + x * x, 0));
  return Array.from(vector, (x) => x / norm);
}

async function generate(client, question, passages) {
  try {
    // The same request as ask.generate: no thinking or effort settings, so Haiku's defaults apply.
    const response = await client.messages.create({
      model: MODEL,
      max_tokens: MAX_TOKENS,
      system: SYSTEM_PROMPT,
      messages: [{ role: "user", content: buildUserMessage(question, passages) }],
    });
    const text = response.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    return { text, stopReason: response.stop_reason, usage: response.usage };
  } catch (e) {
    const status = e instanceof APIError ? e.status : undefined;
    log("claude_error", { status, name: e?.constructor?.name });
    // A spend limit set in the Claude Console (the demo's workspace has a monthly one) comes
    // back as HTTP 400 "You have reached your specified ... API usage limits". The SDK has no
    // separate error class for it, so it is recognized by that text. The amount isn't shown.
    if (e instanceof BadRequestError && /reached your specified .*API usage limits/i.test(e.apiMessage ?? e.message)) {
      throw new HttpError(503, "usage_limit",
        "The demo's usage limit for this month has been reached. Please try again later.");
    }
    if (e instanceof RateLimitError || e instanceof InternalServerError) {
      throw new HttpError(503, "model_busy",
        "The answering model is busy right now. Please try again in a minute.");
    }
    if (e instanceof AuthenticationError || e instanceof PermissionDeniedError || e instanceof PaymentRequiredError) {
      throw new HttpError(503, "demo_unavailable",
        "The demo can't answer questions right now. Please try again later.");
    }
    if (e instanceof APIConnectionError) {
      throw new HttpError(504, "model_unreachable",
        "The answering model couldn't be reached. Please try again in a moment.");
    }
    throw new HttpError(502, "model_error", "Something went wrong while answering. Please try again.");
  }
}

/**
 * deps: { index (from retrieval.loadIndex), makeClient(env) -> Anthropic client, now() }
 * env:  { AI, LIMITER, ANTHROPIC_API_KEY, and the settings above as vars }
 */
export function createHandler({ index, makeClient, now = () => Date.now() }) {
  return async function handle(request, env) {
    const cfg = settings(env);
    const url = new URL(request.url);
    const origin = request.headers.get("Origin");
    const allowed = origin !== null && cfg.origins.includes(origin);
    const cors = allowed ? corsHeaders(origin) : {};

    try {
      if (url.pathname === "/health" && request.method === "GET") return json({ ok: true }, 200, cors);
      if (url.pathname !== "/ask") throw new HttpError(404, "not_found", "Not found. Questions go to POST /ask.");
      if (!allowed) {
        throw new HttpError(403, "origin_not_allowed", "This service only answers questions from the demo page.");
      }
      if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
      if (request.method !== "POST") {
        throw new HttpError(405, "method_not_allowed", "Send questions with POST.", { Allow: "POST, OPTIONS" });
      }

      const question = await readQuestion(request, cfg.maxChars);

      const t = now();
      const visitor = await visitorId(request.headers.get("CF-Connecting-IP") || "unknown", t);
      const check = await env.LIMITER.getByName("global").check(visitor, cfg.limits, t);
      if (!check.ok) {
        log("limited", { reason: check.reason });
        throw limitError(check);
      }

      const queryEmbedding = await embedQuestion(env, question);
      const { passages, offTopic } = search(index, queryEmbedding, question);
      if (offTopic) {
        log("off_topic");
        return json({ answer: OFF_TOPIC_ANSWER, offTopic: true, stopReason: "off_topic", passages: [] }, 200, cors);
      }

      const result = await generate(makeClient(env), question, passages);
      log("answered", { stopReason: result.stopReason, input: result.usage?.input_tokens,
                        output: result.usage?.output_tokens, remainingToday: check.remainingToday });
      const answer = result.stopReason === "refusal" && !result.text
        ? "Claude declined to answer this question."
        : result.text;
      return json({
        answer,
        offTopic: false,
        stopReason: result.stopReason,
        passages: passages.map((p, i) => ({ n: i + 1, paper: p.paper, system: p.system, section: p.section, text: p.text })),
      }, 200, cors);
    } catch (e) {
      if (e instanceof HttpError) {
        return json({ error: { code: e.code, message: e.message } }, e.status, { ...cors, ...e.headers });
      }
      log("internal_error", { message: String(e?.message ?? e) });
      return json({ error: { code: "internal_error", message: "Something went wrong. Please try again." } }, 500, cors);
    }
  };
}
