/** Tests for the page's answer renderer (docs/render.js). Run from demo/worker: npm test */
import assert from "node:assert/strict";
import { test } from "node:test";

import { isCard, paperLabel, renderAnswer, sectionLabel } from "../../../docs/render.js";

test("HTML in the answer is escaped, never rendered", () => {
  const { html } = renderAnswer('<img src=x onerror="alert(1)"> <script>x</script> [1]', 8);
  assert.doesNotMatch(html, /<img|<script/);
  assert.match(html, /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
});

test("citations become buttons and are collected", () => {
  const { html, cited } = renderAnswer("VISID uses Ward's linkage [2][5], and reVISID too [1, 3].", 8);
  assert.equal((html.match(/class="cite"/g) || []).length, 4);
  assert.match(html, /data-n="2"[^>]*>2<\/button><button[^>]*data-n="5"/);
  assert.deepEqual([...cited].sort(), [1, 2, 3, 5]);
});

test("ranges are expanded; numbers outside the passages stay plain text", () => {
  const { html, cited } = renderAnswer("A [2-4]. B [9]. C [0]. Year [2024].", 8);
  assert.deepEqual([...cited], [2, 3, 4]);
  assert.match(html, /B \[9\]\. C \[0\]\. Year \[2024\]\./);
});

test("paragraphs, lists and bold are formatted", () => {
  const { html } = renderAnswer("Intro **bold** [1].\n\n- one [2]\n- two\n\n1. first\n2. second\nAfter", 8);
  assert.match(html, /^<p>Intro <strong>bold<\/strong> <button/);
  assert.match(html, /<ul><li>one <button[^]*<\/li><li>two<\/li><\/ul>/);
  assert.match(html, /<ol><li>first<\/li><li>second<\/li><\/ol>\n<p>After<\/p>/);
});

test("bold markers can't smuggle markup", () => {
  const { html } = renderAnswer("**<b onclick=x>hi</b>**", 8);
  assert.equal(html, "<p><strong>&lt;b onclick=x&gt;hi&lt;/b&gt;</strong></p>");
});

test("labels for papers and sections", () => {
  assert.equal(paperLabel({ system: "VISID" }), "VISID");
  assert.equal(paperLabel({ system: "" }), "Air traffic control paper");
  assert.equal(sectionLabel("SYSTEM OVERVIEW AND DESCRIPTION > 5.3 Comparison View"), "System overview and description › 5.3 Comparison View");
  assert.equal(sectionLabel("V. BEHAVE Overview > E. Cluster Panel"), "V. BEHAVE Overview › E. Cluster Panel");
  assert.equal(isCard("Key facts"), true);
  assert.equal(isCard("Abstract"), false);
});
