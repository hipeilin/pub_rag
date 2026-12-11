/**
 * render.js: turn an answer from the Worker into safe HTML.
 *
 * The answer text is escaped first, so nothing in it can become markup. Then a small subset
 * of Markdown that Claude tends to use is formatted (paragraphs, bullet and numbered lists,
 * **bold**), and citations like [2] or [1][4] become buttons that open the source passage.
 */

export function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

const LIST_ITEM = /^\s*(?:([-*•])|(\d+)[.)])\s+(.*)$/;

/** Citations inside already-escaped text: [3], [1][4], [1, 4], [2-4]. */
function linkCitations(html, passageCount, cited) {
  return html.replace(/\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g, (match, inner) => {
    const numbers = [];
    for (const part of inner.split(/\s*,\s*/)) {
      const range = part.split(/\s*[–-]\s*/).map(Number);
      if (range.length === 2 && range[1] >= range[0] && range[1] - range[0] < 10) {
        for (let n = range[0]; n <= range[1]; n++) numbers.push(n);
      } else {
        numbers.push(...range);
      }
    }
    if (!numbers.length || numbers.some((n) => n < 1 || n > passageCount)) return match;
    return numbers.map((n) => {
      cited.add(n);
      return `<button type="button" class="cite" data-n="${n}" aria-label="Show source ${n}">${n}</button>`;
    }).join("");
  });
}

function inline(text, passageCount, cited) {
  let html = escapeHtml(text);
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  return linkCitations(html, passageCount, cited);
}

/**
 * Returns { html, cited } where cited is the set of passage numbers the answer cites.
 * Citation numbers outside 1..passageCount are left as plain text.
 */
export function renderAnswer(text, passageCount) {
  const cited = new Set();
  const out = [];
  for (const block of String(text).trim().split(/\n\s*\n/)) {
    const lines = block.split("\n").filter((l) => l.trim());
    let i = 0;
    while (i < lines.length) {
      const m = lines[i].match(LIST_ITEM);
      if (m) {
        const ordered = Boolean(m[2]);
        const items = [];
        while (i < lines.length) {
          const item = lines[i].match(LIST_ITEM);
          if (!item || Boolean(item[2]) !== ordered) break;
          items.push(`<li>${inline(item[3], passageCount, cited)}</li>`);
          i++;
        }
        const tag = ordered ? "ol" : "ul";
        out.push(`<${tag}>${items.join("")}</${tag}>`);
      } else {
        const para = [];
        while (i < lines.length && !LIST_ITEM.test(lines[i])) {
          para.push(inline(lines[i].replace(/^#{1,6}\s+/, ""), passageCount, cited));
          i++;
        }
        out.push(`<p>${para.join("<br>")}</p>`);
      }
    }
  }
  return { html: out.join("\n"), cited };
}

/** Short label for a paper: its system name, or a short name for the air traffic control paper. */
export function paperLabel(passage) {
  return passage.system || "Air traffic control paper";
}

/** "SYSTEM OVERVIEW > 5.3 Comparison View" -> "System overview › 5.3 Comparison View" style label. */
export function sectionLabel(section) {
  return String(section).split(" > ").map((part) =>
    part === part.toUpperCase() && /[A-Z]{4}/.test(part)
      ? part.charAt(0) + part.slice(1).toLowerCase()
      : part).join(" › ");
}

/** The author-written cards are not paper text, so they are labelled as such. */
export function isCard(section) {
  return section === "Summary card" || section === "Key facts";
}
