// Load test for /search and /ask (#27), run with k6 in Docker: see loadtest/README.md.
//
//   TARGET=search  STRATEGY=hybrid-rerank  VUS=1,2,4  STAGE_S=60
//   TARGET=ask     VUS=1,2  STAGE_S=120     (serve with `poe preview-page` first: stand-in model)
//
// Each VUS value is one stage of STAGE_S seconds with that many users asking back to back,
// so the summary shows how latency grows as requests start to queue.
import http from "k6/http";
import { check } from "k6";
import { Trend, Counter } from "k6/metrics";
import exec from "k6/execution";

const BASE = __ENV.BASE_URL || "http://host.docker.internal:8000";
const TARGET = __ENV.TARGET || "search";
const STRATEGY = __ENV.STRATEGY || "hybrid-rerank";
const STAGE_S = Number(__ENV.STAGE_S || 60);
const LEVELS = (__ENV.VUS || "1,2,4").split(",").map(Number);

const QUERIES = open("../evals/search-latency-queries.txt")
  .split("\n")
  .map((l) => l.split(" ||")[0].trim())
  .filter((l) => l && !l.startsWith("#"));

// One latency trend per concurrency level, so each level gets its own p50/p95/p99.
const latency = {};
const done = {};
for (const n of LEVELS) {
  latency[n] = new Trend(`latency_${n}_users`, true);
  done[n] = new Counter(`requests_${n}_users`);
}

export const options = {
  scenarios: Object.fromEntries(
    LEVELS.map((n, i) => [
      `users_${n}`,
      {
        executor: "constant-vus",
        vus: n,
        duration: `${STAGE_S}s`,
        startTime: `${i * (STAGE_S + 5)}s`,
        env: { LEVEL: String(n) },
        gracefulStop: TARGET === "ask" ? "300s" : "30s",
      },
    ]),
  ),
  summaryTrendStats: ["med", "p(95)", "p(99)", "max", "count"],
};

function search(query) {
  const url = `${BASE}/search?q=${encodeURIComponent(query)}&strategy=${STRATEGY}&limit=10`;
  return http.get(url, { timeout: "60s" });
}

function ask(query) {
  const body = JSON.stringify({ question: query, audience: "general" });
  return http.post(`${BASE}/ask`, body, {
    headers: { "Content-Type": "application/json" },
    timeout: "600s",
  });
}

export default function () {
  const level = Number(__ENV.LEVEL);
  const query = QUERIES[exec.scenario.iterationInTest % QUERIES.length];
  const res = TARGET === "ask" ? ask(query) : search(query);
  const ok = check(res, {
    "status 200": (r) => r.status === 200,
    "ask finished": (r) => TARGET !== "ask" || r.body.includes("event: final"),
  });
  if (ok) {
    latency[level].add(res.timings.duration);
    done[level].add(1);
  }
}
