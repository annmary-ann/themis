// Records the README demo GIF from a real run of the demo page (#22): a headless Chrome
// types the question, asks, waits for the verified answer, scrolls to it and opens the
// first citation, taking a screenshot every 150 ms (every 2 s while it waits).
//
//   docker compose --profile demo up            # with Ollama and qwen2.5:3b
//   cd scripts/demo-gif && npm i playwright@1   # uses the installed Chrome, no download
//   node record.js "<question>" practitioner     # writes frames/ and frames.json
//   uv run --with pillow python build_gif.py ../../docs/img/demo.gif
const { chromium } = require("playwright");
const fs = require("fs");
const QUESTION = process.argv[2];
const AUDIENCE = process.argv[3] || "general";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  fs.rmSync("frames", { recursive: true, force: true });
  fs.mkdirSync("frames");
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  await page.goto("http://localhost:8000/");
  await page.waitForLoadState("networkidle");
  const frames = [];
  let phase = "intro", running = true;
  const loop = (async () => {
    while (running) {
      const t = Date.now();
      const f = `frames/${String(frames.length).padStart(5, "0")}.png`;
      await page.screenshot({ path: f });
      frames.push({ f, t, phase });
      const every = phase === "wait" ? 2000 : 150;
      await sleep(Math.max(0, every - (Date.now() - t)));
    }
  })();
  await sleep(1200);
  phase = "type";
  await page.check(`input[name=audience][value=${AUDIENCE}]`);
  await page.click("#question");
  await page.type("#question", QUESTION, { delay: 45 });
  await sleep(500);
  await page.click("#ask-button");
  phase = "wait";
  const started = Date.now();
  await page.waitForSelector("#result:not([hidden]), #error:not([hidden])", { timeout: 900000 });
  const seconds = Math.round((Date.now() - started) / 1000);
  phase = "answer";
  await sleep(1200);
  await page.evaluate(() => {
    const r = document.querySelector("#result:not([hidden])") || document.querySelector("#error");
    window.scrollTo({ top: r.getBoundingClientRect().top + window.scrollY - 24, behavior: "smooth" });
  });
  await sleep(5000);
  const answer = await page.locator("#answer").innerText();
  const meta = await page.locator("#meta").innerText().catch(() => "");
  const link = page.locator("#answer a").first();
  if (await link.count()) {
    await link.scrollIntoViewIfNeeded();
    await link.hover();
    await sleep(700);
    await link.click();
    phase = "paragraph";
    await page.waitForSelector("#paragraph:not([hidden])");
    await sleep(4500);
  }
  running = false;
  await loop;
  fs.writeFileSync("frames.json", JSON.stringify({ seconds, question: QUESTION, audience: AUDIENCE, answer, meta, frames }, null, 1));
  console.log(`done in ${seconds}s, ${frames.length} frames`);
  console.log(meta);
  console.log(answer.slice(0, 1500));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
