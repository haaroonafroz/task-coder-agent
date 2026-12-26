// Run from frontend with node tests/context.test.mjs
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

let vite, buildChatItems, LLMStatsBar;
before(async () => {
  vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
  ({ buildChatItems } = await vite.ssrLoadModule("/src/hooks/useChatTurns.ts"));
  ({ LLMStatsBar } = await vite.ssrLoadModule("/src/components/LLMStatsBar.tsx"));
});
after(() => vite?.close());
const render = metrics => renderToStaticMarkup(createElement(LLMStatsBar, { metrics }));
const event = (type, data) => ({ type, data, ts: "2026-01-01" });
const budget = {
  context_length: 8192, server_limit: 16384, prompt_tokens: 3000,
  estimated: true, output_tokens: 2048, safety_margin: 256,
};
const call = {
  role: "ask", model_used: "p/model", call_id: "one", tokens_prompt: 4096,
  tokens_prompt_source: "usage.prompt_tokens", prompt_budget: budget,
};

test("grouped calls keep their own budgets and deduplicate paired stream events", () => {
  const [turn] = buildChatItems([], [
    event("ask.started", {}), event("llm.stream.end", call), event("llm.call", call),
    event("llm.call", { ...call, call_id: "two", model_used: "q/model",
      fallback_used: true, tokens_prompt_source: "estimated",
      prompt_budget: { ...budget, context_length: 16384 } }),
    event("ask.replied", { answer: "done" }),
  ]);
  assert.equal(turn.previousCalls.length, 1);
  const first = render(turn.previousCalls[0]);
  assert.match(first, /50%/);
  assert.ok(first.includes((1792).toLocaleString() + " available for input"));
  assert.ok(first.includes("server " + (16384).toLocaleString()));
  const second = render(turn.metrics);
  assert.match(second, /q\/model \(fallback\)/);
  assert.match(second, /prompt \(est.\)/);
  assert.ok(second.includes((11080).toLocaleString() + " available for input"));
});

test("older events retain usage without inventing a capacity", () => {
  const [turn] = buildChatItems([], [event("llm.call", {
    ...call, role: "worker", tokens_prompt: 0, prompt_budget: undefined,
  })]);
  assert.match(render(turn.metrics), /0 prompt/);
  assert.doesNotMatch(render(turn.metrics), /available for input|NaN|%/);
});
