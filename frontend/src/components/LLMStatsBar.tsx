import type { LLMMetrics } from "../api/types";

function speed(tokens: number, ms: number): string {
  if (!ms || ms <= 0 || !tokens) return "—";
  return `${(tokens / (ms / 1000)).toFixed(1)} tok/s`;
}

export function LLMStatsBar({ metrics }: { metrics?: LLMMetrics }) {
  if (!metrics) return null;

  const budget = metrics.prompt_budget;
  // Usage includes cached input. If usage was estimated, prefer preflight
  // counting, which can include the server's actual chat template.
  const useBudget = budget && (!metrics.tokens_prompt_source || metrics.tokens_prompt_source === "estimated");
  const prompt = useBudget ? budget.prompt_tokens : metrics.tokens_prompt;
  const promptEstimated = useBudget ? budget.estimated : metrics.tokens_prompt_source
    ? metrics.tokens_prompt_source === "estimated" : metrics.tokens_estimated;
  const outputEstimated = metrics.tokens_generated_source
    ? metrics.tokens_generated_source === "estimated" : metrics.tokens_estimated;
  const free = budget ? Math.max(0, budget.context_length - prompt - budget.output_tokens - budget.safety_margin) : 0;
  const pct = (n: number) => budget ? 100 * n / budget.context_length : 0;
  const approximate = promptEstimated || budget?.context_source === "fallback";

  return (
    <div className="llm-stats-bar">
      <div className="llm-stats-row">
        <span>{metrics.model_used}{metrics.fallback_used && " (fallback)"}</span>
        {metrics.thinking_level && <span>thinking {metrics.thinking_level}</span>}
        <span>{metrics.total_ms.toFixed(0)} ms total</span>
      </div>
      <div className="llm-stats-row">
        {metrics.tokens_prefill !== undefined && metrics.server_prompt_ms &&
          <span>prefill {speed(metrics.tokens_prefill, metrics.server_prompt_ms)}</span>}
        <span>decode {speed(metrics.tokens_generated, metrics.decode_ms)}</span>
        <span>{metrics.tokens_generated.toLocaleString()} generated{outputEstimated && " (est.)"}</span>
      </div>
      <div className="llm-context-row">
        <span>
          {prompt.toLocaleString()} prompt{promptEstimated && " (est.)"}
          {budget && <> / {budget.context_length.toLocaleString()} tokens ({Math.round(pct(prompt))}%)
            {budget.context_source === "fallback" && " · default capacity (est.)"}
            {budget.server_limit && budget.server_limit !== budget.context_length &&
              ` · server ${budget.server_limit.toLocaleString()}`}
          </>}
        </span>
        {budget && <>
          <div className="llm-context-track" aria-hidden="true">
            <div className="llm-context-fill" style={{ width: `${pct(prompt)}%` }} />
            <div className="llm-context-output" style={{ width: `${pct(budget.output_tokens)}%` }} />
          </div>
          <span>
            {budget.output_tokens.toLocaleString()} reserved for output · {budget.safety_margin.toLocaleString()} margin
            {" · "}{free.toLocaleString()} available for input{approximate && " (est.)"}
          </span>
        </>}
      </div>
    </div>
  );
}
