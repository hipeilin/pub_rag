/**
 * app.js: the demo page. Sends the question to the Cloudflare Worker and shows the answer
 * with its cited source passages. The Worker does all the work (retrieval, prompt, Claude).
 */

import { escapeHtml, isCard, paperLabel, renderAnswer, sectionLabel } from "./render.js";

// The page served locally (python -m http.server) talks to a local Worker (wrangler dev).
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = LOCAL ? "http://localhost:8787/ask" : "https://pub-rag-demo.hipeilin.workers.dev/ask";
const TIMEOUT_MS = 70_000;

const form = document.querySelector("#ask-form");
const input = document.querySelector("#question");
const button = document.querySelector("#ask-button");
const counter = document.querySelector("#counter");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const maxChars = Number(input.getAttribute("maxlength"));

function updateCounter() {
  const n = [...input.value].length;
  counter.textContent = `${n} / ${maxChars}`;
  counter.classList.toggle("near-limit", n > maxChars * 0.9);
}

function setLoading(loading) {
  button.disabled = loading;
  form.setAttribute("aria-busy", String(loading));
  status.hidden = !loading;
  for (const b of document.querySelectorAll(".example")) b.disabled = loading;
}

function showError(message) {
  result.innerHTML = `<div class="error" role="alert"><strong>Sorry.</strong> ${escapeHtml(message)}</div>`;
}

function showAnswer(question, data) {
  const passages = data.passages || [];
  const { html, cited } = renderAnswer(data.answer || "", passages.length);
  const parts = [
    `<p class="asked"><span>You asked</span> ${escapeHtml(question)}</p>`,
    `<div class="answer">${html}</div>`,
  ];
  if (data.stopReason === "max_tokens") {
    parts.push(`<p class="note">The answer was cut off because it reached the length limit.</p>`);
  }
  if (passages.length) {
    const items = passages.map((p) => {
      const card = isCard(p.section);
      return `<li id="source-${p.n}" class="source${cited.has(p.n) ? " cited" : ""}">
        <details>
          <summary>
            <span class="num">${p.n}</span>
            <span class="label"><span class="paper">${escapeHtml(paperLabel(p))}</span>
            <span class="section">${card ? "Summary written by the author" : escapeHtml(sectionLabel(p.section))}</span></span>
            ${cited.has(p.n) ? "" : '<span class="uncited">not cited</span>'}
          </summary>
          <div class="passage">
            <p class="title">${escapeHtml(p.paper)}</p>
            <p class="text">${escapeHtml(p.text)}</p>
          </div>
        </details>
      </li>`;
    });
    parts.push(`<section class="sources" aria-labelledby="sources-heading">
      <h2 id="sources-heading">Sources</h2>
      <p class="hint">Passages retrieved from the papers. Select a number in the answer, or a source below, to read it.</p>
      <ol>${items.join("")}</ol>
    </section>`);
  }
  result.innerHTML = parts.join("\n");
}

function openSource(n) {
  const item = document.querySelector(`#source-${n}`);
  if (!item) return;
  const details = item.querySelector("details");
  details.open = true;
  item.classList.remove("flash");
  void item.offsetWidth;                         // restart the highlight animation
  item.classList.add("flash");
  item.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
  details.querySelector("summary").focus({ preventScroll: true });
}

async function ask(question) {
  setLoading(true);
  result.innerHTML = "";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    const data = await res.json().catch(() => null);
    if (!res.ok || !data) {
      showError(data?.error?.message || `The demo service answered with an error (${res.status}). Please try again.`);
    } else {
      showAnswer(question, data);
    }
  } catch (e) {
    showError(e.name === "AbortError"
      ? "The answer took too long. Please try again."
      : "Couldn't reach the demo service. Check your connection and try again.");
  } finally {
    clearTimeout(timer);
    setLoading(false);
    result.focus({ preventScroll: true });
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question) {
    input.focus();
    return;
  }
  if (!button.disabled) ask(question);
});

input.addEventListener("input", updateCounter);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});

for (const example of document.querySelectorAll(".example")) {
  example.addEventListener("click", () => {
    input.value = example.textContent.trim();
    updateCounter();
    form.requestSubmit();
  });
}

result.addEventListener("click", (e) => {
  const cite = e.target.closest(".cite");
  if (cite) openSource(cite.dataset.n);
});

updateCounter();
