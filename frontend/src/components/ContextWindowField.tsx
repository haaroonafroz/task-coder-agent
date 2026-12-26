import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { ContextLength, ContextWindow, MissionsSettingsPayload } from "../api/types";

const presets = [8192, 16384, 32768, 65536, 131072];

interface FieldProps {
  label: string;
  value: ContextLength | null;
  inherited?: ContextLength;
  disabled: boolean;
  onSave: (value: ContextLength | null) => void;
}

export function ContextWindowField({ label, value, inherited, disabled, onSave }: FieldProps) {
  const [draft, setDraft] = useState<string | null>(null);
  useEffect(() => setDraft(null), [value]);
  const custom = draft !== null || (typeof value === "number" && !presets.includes(value));
  const input = draft ?? String(value ?? "");
  const valid = /^\d+$/.test(input) && Number.isSafeInteger(Number(input)) && Number(input) > 0;
  const apply = () => {
    if (valid && !disabled) {
      if (Number(input) !== value) onSave(Number(input));
      else setDraft(null);
    }
  };

  return (
    <div className="settings-row context-controls">
      <label>
        {label}
        <select disabled={disabled} value={custom ? "custom" : value ?? "inherit"}
          onChange={(e) => {
            const next = e.target.value;
            if (next === "custom") {
              setDraft(typeof value === "number" ? String(value) : "");
              return;
            }
            setDraft(null);
            onSave(next === "inherit" ? null : next === "auto" ? next : Number(next));
          }}>
          {inherited !== undefined && <option value="inherit">Inherit ({inherited.toLocaleString()})</option>}
          <option value="auto">Auto (detect server)</option>
          {presets.map(n => <option key={n} value={n}>{n / 1024}K ({n.toLocaleString()})</option>)}
          <option value="custom">Custom</option>
        </select>
      </label>
      {custom && <>
        <label>Tokens
          <input inputMode="numeric" placeholder="128000" value={input} disabled={disabled}
            aria-invalid={!valid} onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") apply(); }} />
        </label>
        <button disabled={disabled || !valid || draft === null} onClick={apply}>Apply</button>
        {!valid && <span className="settings-help">Enter a positive whole number.</span>}
      </>}
    </div>
  );
}

type Provider = MissionsSettingsPayload["llm"]["providers"][number];

export function ProviderCapacity({ provider, settings }: {
  provider: Provider;
  settings: MissionsSettingsPayload;
}) {
  const [role, setRole] = useState("orchestrator");
  const [info, setInfo] = useState<ContextWindow | null>(null);
  const [failed, setFailed] = useState(false);
  const forceRefresh = useRef(false);
  const [refresh, setRefresh] = useState(0);
  const { id, model, models_by_role, adapter, base_url, api_key_set } = provider;
  const selectedModel = models_by_role[role] || model || id;
  const configured = provider.context_length ?? settings.llm.context_length;

  useEffect(() => {
    let active = true;
    setInfo(null);
    setFailed(false);
    const force = forceRefresh.current;
    forceRefresh.current = false;
    api.modelContext(id, role, force)
      .then(result => { if (active) setInfo(result); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [id, role, configured, selectedModel, adapter, base_url, api_key_set, refresh]);

  const oversized = info && settings.llm.output_mode === "manual"
    ? Object.entries(settings.roles)
        .filter(([name, cfg]) => (models_by_role[name] || model || id) === selectedModel
          && cfg.max_tokens + info.safety_margin >= info.context_length)
        .map(([name]) => name)
    : [];

  return (
    <div className="settings-help" aria-live="polite">
      <div className="settings-row context-controls">
        {Object.keys(models_by_role).length > 0 &&
          <select aria-label="Inspect role" value={role} onChange={e => setRole(e.target.value)}>
            {Object.keys(settings.roles).map(name =>
              <option key={name} value={name}>{name} · {models_by_role[name] || model || id}</option>)}
          </select>}
        <span>{info
          ? `Server ${info.server_limit?.toLocaleString() ?? "unknown"} · Effective ${info.context_length.toLocaleString()} tokens`
          : failed ? "Capacity check failed" : "Checking capacity…"}</span>
        <button disabled={!info && !failed} onClick={() => { forceRefresh.current = true; setRefresh(n => n + 1); }}>Refresh</button>
      </div>
      {info && !info.server_limit && <p>
        {info.context_source === "fallback" ? "Auto uses the default window." : "Using the configured limit."}
        {" "}Verify the running model’s capacity before sending long prompts.
      </p>}
      {info?.server_limit && typeof configured === "number" && configured > info.server_limit &&
        <p>The server caps your {configured.toLocaleString()} token setting.
          {adapter === "llamacpp_qwen" && " Check llama.cpp’s --ctx-size and parallel slots."}</p>}
      {oversized.length > 0 && <p>
        Manual output leaves no prompt space for {oversized.join(", ")}.
        Choose Auto output or lower the limits in Agent.
      </p>}
    </div>
  );
}
