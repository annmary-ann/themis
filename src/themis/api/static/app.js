// The Themis demo page (#22): ask, watch each step, read the verified answer, open
// any citation. No framework. Text from the server is only ever set as textContent,
// never parsed as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function headers() {
  const h = { "Content-Type": "application/json" };
  const key = $("api-key").value.trim();
  if (key) h["Authorization"] = `Bearer ${key}`;
  return h;
}

async function problemText(response) {
  try {
    const p = await response.json();
    return `${p.detail}${p.request_id ? ` (request ${p.request_id})` : ""}`;
  } catch {
    return `${response.status} ${response.statusText}`;
  }
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

// ---------- progress ----------

function addStep(data) {
  const list = $("progress");
  for (const item of list.children) item.classList.remove("active");
  const item = el("li", data.message, "active");
  item.dataset.step = data.step;
  list.append(item);
}

// ---------- the answer ----------

// Same layout rules as themis.agent.present: numbered markers and a Sources list,
// or full pinpoints inline for advocates. The words are never changed.
function renderAnswer(final, audience) {
  const byLabel = new Map(final.citations.map((c) => [c.label, c.paragraph]));
  const numbers = new Map();
  const answer = $("answer");
  answer.replaceChildren();

  for (const block of final.text.split(/\n\s*\n/)) {
    const lines = block.split("\n");
    const isList = lines.every((l) => /^\s*[-*•]\s+/.test(l));
    const container = isList ? el("ul") : el("p");
    for (const line of lines) {
      const target = isList ? el("li") : container;
      const textLine = isList ? line.replace(/^\s*[-*•]\s+/, "") : line;
      appendWithCitations(target, textLine, byLabel, numbers, audience);
      if (isList) container.append(target);
      else if (line !== lines[lines.length - 1]) container.append(document.createTextNode(" "));
    }
    answer.append(container);
  }

  const sources = $("sources");
  sources.replaceChildren();
  if (audience !== "practitioner" && numbers.size) {
    for (const [label] of numbers) {
      const item = el("li");
      item.append(citationLink(byLabel.get(label), byLabel.get(label).anchor.replace(/^\[|\]$/g, "")));
      sources.append(item);
    }
  }
  $("sources-block").hidden = sources.children.length === 0;
}

function appendWithCitations(target, text, byLabel, numbers, audience) {
  const pattern = /\s*\[S(\d+)\]/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    target.append(document.createTextNode(text.slice(last, match.index)));
    last = match.index + match[0].length;
    const label = `S${match[1]}`;
    const paragraph = byLabel.get(label);
    if (!paragraph) continue;
    if (!numbers.has(label)) numbers.set(label, numbers.size + 1);
    target.append(document.createTextNode(" "));
    const shown = audience === "practitioner" ? paragraph.anchor : `[${numbers.get(label)}]`;
    target.append(citationLink(paragraph, shown, audience === "practitioner" ? "pinpoint" : "marker"));
  }
  target.append(document.createTextNode(text.slice(last)));
}

function citationLink(paragraph, text, className) {
  const link = el("a", text, className);
  link.href = paragraph.url;
  link.title = paragraph.anchor;
  link.addEventListener("click", (event) => {
    event.preventDefault();
    openParagraph(paragraph.url);
  });
  return link;
}

async function openParagraph(url) {
  const panel = $("paragraph");
  $("paragraph-anchor").textContent = "Loading…";
  $("paragraph-meta").textContent = "";
  $("paragraph-text").replaceChildren();
  panel.hidden = false;
  const response = await fetch(url, { headers: headers() });
  if (!response.ok) {
    $("paragraph-anchor").textContent = await problemText(response);
    return;
  }
  const p = await response.json();
  $("paragraph-anchor").textContent = p.anchor;
  const pages = p.page_start === p.page_end ? `page ${p.page_start}` : `pages ${p.page_start}–${p.page_end}`;
  $("paragraph-meta").textContent = `${p.title} · ${pages}`;
  for (const part of p.text.split(/\n\s*\n/)) $("paragraph-text").append(el("p", part.trim()));
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------- the stream ----------

async function* serverEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { event, data: JSON.parse(data) }; // ": keep-alive" comments carry none
    }
  }
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  const audience = new FormData($("ask-form")).get("audience");
  store.set("themis.audience", audience);
  clearResult();
  $("ask-button").disabled = true;
  $("ask-button").textContent = "Working…";
  const started = performance.now();

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({ question, audience }),
    });
    if (response.status === 401) {
      $("key-row").hidden = false;
      $("api-key").focus();
    }
    if (!response.ok) {
      showError(await problemText(response));
      return;
    }
    if ($("api-key").value.trim()) store.set("themis.key", $("api-key").value.trim());

    for await (const { event: name, data } of serverEvents(response)) {
      if (name === "status") addStep(data);
      else if (name === "error") showError(`${data.detail} (request ${data.request_id})`);
      else if (name === "final") showFinal(data, audience, (performance.now() - started) / 1000);
    }
  } catch (err) {
    showError(`The connection failed: ${err.message}`);
  } finally {
    for (const item of $("progress").children) item.classList.remove("active");
    $("ask-button").disabled = false;
    $("ask-button").textContent = "Ask";
  }
}

function clearResult() {
  $("progress").replaceChildren();
  $("result").hidden = true;
  $("saved-note").hidden = true;
  $("error").hidden = true;
  $("paragraph").hidden = true;
}

function showFinal(final, audience, seconds) {
  $("result").hidden = false;
  $("result").classList.toggle("declined", final.status === "declined");
  if (final.status === "answered") {
    renderAnswer(final, audience);
  } else {
    $("answer").replaceChildren(el("p", final.text));
    $("sources-block").hidden = true;
  }
  // The searches are shown folded away on a decline only (#84).
  const queries = final.status === "declined" ? final.queries || [] : [];
  $("search-list").replaceChildren(...queries.map((q) => el("li", q)));
  $("searches").hidden = queries.length === 0;
  $("searches").open = false;
  // Citations the draft made, as in the progress message: not ones borrowed for an
  // uncited sentence (#101).
  const cited = final.checks.filter((c) => c.label !== null && !c.inherited);
  const supported = cited.filter((c) => c.supported).length;
  // The checks cover the draft: citations that failed were removed before display.
  let citations = null;
  if (cited.length === supported && supported > 0) citations = `${supported} citations verified`;
  else if (cited.length > supported) {
    citations = `${supported} of ${cited.length} draft citations verified, the rest removed`;
  }
  const parts = [
    final.status === "answered" ? "Answered" : "Declined",
    ...(citations ? [citations] : []),
    `${final.usage.model_calls} model calls`,
    `${seconds.toFixed(0)} s`,
  ];
  if (final.reason) parts.push(final.reason);
  $("meta").textContent = parts.join(" · ");
}

// ---------- saved answers (#31) ----------

// On a free CPU host a live answer takes minutes, so the page also offers answers
// recorded through the same /ask stream (scripts/record_examples.py), shown unedited
// and labelled as saved. Their citations open live from the database like any other.
async function loadExamples() {
  let saved;
  try {
    const response = await fetch("/static/examples.json");
    if (!response.ok) return;
    saved = await response.json();
  } catch {
    return;
  }
  const list = $("example-list");
  for (const example of saved.examples) {
    const button = el("button", example.question, "example");
    button.type = "button";
    button.addEventListener("click", () => showExample(example, saved));
    const item = el("li");
    item.append(button);
    list.append(item);
  }
  $("examples").hidden = list.children.length === 0;
}

function showExample(example, saved) {
  clearResult();
  $("question").value = example.question;
  const choice = document.querySelector(`input[name=audience][value="${CSS.escape(example.audience)}"]`);
  if (choice) choice.checked = true;
  for (const step of example.steps) addStep(step);
  for (const item of $("progress").children) item.classList.remove("active");
  showFinal(example.final, example.audience, example.seconds);
  $("saved-note").textContent =
    `Saved answer, recorded ${saved.recorded} with ${saved.model} on a laptop CPU. ` +
    "Press Ask for a live one: it takes a few minutes here.";
  $("saved-note").hidden = false;
}

// ---------- start ----------

document.addEventListener("DOMContentLoaded", () => {
  const audience = store.get("themis.audience");
  const choice = audience && document.querySelector(`input[name=audience][value="${CSS.escape(audience)}"]`);
  if (choice) choice.checked = true;
  const key = store.get("themis.key");
  if (key) {
    $("api-key").value = key;
    $("key-row").hidden = false;
  }
  $("ask-form").addEventListener("submit", ask);
  $("close-paragraph").addEventListener("click", () => { $("paragraph").hidden = true; });
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("ask-form").requestSubmit();
  });
  loadExamples();
});
