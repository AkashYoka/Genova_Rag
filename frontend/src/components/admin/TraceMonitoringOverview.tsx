"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, Brain, Coins, Timer } from "lucide-react";
import { api } from "@/lib/api";
import { formatUsd } from "@/lib/admin";
import {
  BarChart,
  Callout,
  Card,
  EmptyState,
  Stat,
  StatGrid,
} from "@/components/admin/console/ConsoleUI";

type MonitoringPayload = {
  usage?: {
    total_queries?: number;
    queries_today?: number;
    unique_active_users?: number;
    single_document_queries?: number;
    whole_corpus_queries?: number;
  };
  performance?: {
    avg_response_latency_ms?: number | null;
    p50_latency_ms?: number | null;
    p95_latency_ms?: number | null;
    avg_retrieval_latency_ms?: number | null;
    avg_reranking_latency_ms?: number | null;
    avg_sql_hydration_latency_ms?: number | null;
    avg_llm_generation_latency_ms?: number | null;
  };
  cost?: {
    estimated_total_usd?: number | null;
    avg_cost_per_query_usd?: number | null;
    bedrock_reranking_cost_usd?: number | null;
    llm_input_tokens?: number;
    llm_output_tokens?: number;
    estimated_daily_usd?: number | null;
    estimated_monthly_usd?: number | null;
    note?: string;
  };
  retrieval_quality?: {
    recall_at_5?: number | null;
    recall_at_10?: number | null;
    recall_at_20?: number | null;
    precision_at_k?: number | null;
    mrr?: number | null;
    ndcg_at_10?: number | null;
    retrieval_failure_rate?: number | null;
    note?: string;
  };
  conversation_memory?: {
    total_compaction_events?: number;
    avg_tokens_before?: number | null;
    avg_tokens_after?: number | null;
    avg_compression_ratio?: number | null;
    avg_summarization_latency_ms?: number | null;
    compaction_failure_rate?: number | null;
  };
  reliability?: {
    successful_queries?: number;
    failed_queries?: number;
    partial_queries?: number;
    bedrock_failures?: number;
    embedding_failures?: number;
    sql_hydration_failures?: number;
    llm_timeouts?: number;
  };
  charts?: {
    query_volume?: Array<{ date: string; count: number }>;
    latency?: Array<{ date: string; avg_ms?: number | null; p95_ms?: number | null }>;
    cost_per_day?: Array<{ date: string; estimated_cost_usd: number }>;
    tokens?: Array<{ date: string; input_tokens: number; output_tokens: number }>;
    stage_latency_avg_ms?: Record<string, number | null | undefined>;
    single_vs_whole_corpus?: { single_document?: number; whole_corpus?: number };
    compaction_frequency?: Array<{ date: string; count: number }>;
    errors_by_stage?: Array<{ stage: string; count: number }>;
  };
};

function formatMs(value?: number | null): string {
  if (value == null || Number.isNaN(value)) return "—";
  if (value < 1000) return `${Math.round(value)} ms`;
  return `${(value / 1000).toFixed(2)} s`;
}

function formatPct(value?: number | null): string {
  if (value == null || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function MetricBarChart({
  points,
  valueKey,
  ariaLabel,
  formatValue,
}: {
  points: Array<Record<string, unknown>>;
  valueKey: string;
  ariaLabel: string;
  formatValue: (n: number) => string;
}) {
  const adapted = points.map((p) => ({
    date: String(p.date || ""),
    total_tokens: Number(p[valueKey] ?? 0),
    estimated_cost_usd: Number(p[valueKey] ?? 0),
  }));
  return (
    <BarChart
      points={adapted}
      valueKey="total_tokens"
      formatValue={formatValue}
      ariaLabel={ariaLabel}
    />
  );
}

/** Performance / cost / compaction overview rendered inside Answer traces. */
export function TraceMonitoringOverview() {
  const [data, setData] = useState<MonitoringPayload | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [provider, setProvider] = useState("");
  const [status, setStatus] = useState("");
  const [days, setDays] = useState(30);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const end = new Date();
      const start = new Date(end.getTime() - days * 24 * 60 * 60 * 1000);
      const params = new URLSearchParams({
        start: start.toISOString().slice(0, 10),
        end: end.toISOString().slice(0, 10),
      });
      if (provider) params.set("provider", provider);
      if (status) params.set("status", status);
      const result = await api.get<MonitoringPayload>(
        `/api/v1/admin/ai-monitoring?${params.toString()}`,
      );
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load monitoring");
      setData(null);
    } finally {
      setLoading(false);
    }
  }, [days, provider, status]);

  useEffect(() => {
    void load();
  }, [load]);

  const usage = data?.usage;
  const perf = data?.performance;
  const cost = data?.cost;
  const quality = data?.retrieval_quality;
  const memory = data?.conversation_memory;
  const reliability = data?.reliability;
  const charts = data?.charts;

  const stageRows = useMemo(() => {
    const stages = charts?.stage_latency_avg_ms || {};
    return Object.entries(stages)
      .filter(([, v]) => v != null)
      .sort((a, b) => Number(b[1]) - Number(a[1]));
  }, [charts]);

  return (
    <div className="adm-stack">
      <Card title="Overview filters" description="Same Answer traces data, aggregated.">
        <div className="adm-card__body--pad" style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
          <label className="adm-field">
            <span>Days</span>
            <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
              <option value={7}>Last 7 days</option>
              <option value={30}>Last 30 days</option>
              <option value={90}>Last 90 days</option>
            </select>
          </label>
          <label className="adm-field">
            <span>Provider</span>
            <select value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option value="">All</option>
              <option value="bedrock">Bedrock</option>
              <option value="ollama">Ollama</option>
            </select>
          </label>
          <label className="adm-field">
            <span>Status</span>
            <select value={status} onChange={(e) => setStatus(e.target.value)}>
              <option value="">All</option>
              <option value="success">Success</option>
              <option value="failed">Failed</option>
              <option value="partial">Partial</option>
            </select>
          </label>
          <button type="button" className="adm-btn" onClick={() => void load()} disabled={loading}>
            Refresh
          </button>
        </div>
      </Card>

      {error ? (
        <Callout tone="danger" icon={<AlertTriangle />}>
          {error}
        </Callout>
      ) : null}

      {loading && !data ? (
        <EmptyState title="Loading overview" text="Aggregating answer traces…" />
      ) : null}

      {data ? (
        <>
          <Card title="Usage">
            <StatGrid>
              <Stat label="Total AI queries" value={String(usage?.total_queries ?? 0)} />
              <Stat label="Queries today" value={String(usage?.queries_today ?? 0)} />
              <Stat label="Unique active users" value={String(usage?.unique_active_users ?? 0)} />
              <Stat label="Single-document" value={String(usage?.single_document_queries ?? 0)} />
              <Stat label="Whole-corpus" value={String(usage?.whole_corpus_queries ?? 0)} />
            </StatGrid>
          </Card>

          <Card title="Performance">
            <StatGrid>
              <Stat label="Avg response" value={formatMs(perf?.avg_response_latency_ms)} icon={<Timer />} />
              <Stat label="p50" value={formatMs(perf?.p50_latency_ms)} />
              <Stat label="p95" value={formatMs(perf?.p95_latency_ms)} />
              <Stat label="Avg retrieval" value={formatMs(perf?.avg_retrieval_latency_ms)} />
              <Stat label="Avg rerank" value={formatMs(perf?.avg_reranking_latency_ms)} />
              <Stat label="Avg hydration" value={formatMs(perf?.avg_sql_hydration_latency_ms)} />
              <Stat label="Avg generation" value={formatMs(perf?.avg_llm_generation_latency_ms)} />
            </StatGrid>
          </Card>

          <Card title="Cost" description={cost?.note}>
            <StatGrid>
              <Stat label="Estimated total" value={formatUsd(cost?.estimated_total_usd)} icon={<Coins />} />
              <Stat label="Avg / query" value={formatUsd(cost?.avg_cost_per_query_usd)} />
              <Stat label="Rerank cost" value={formatUsd(cost?.bedrock_reranking_cost_usd)} />
              <Stat label="Input tokens" value={(cost?.llm_input_tokens ?? 0).toLocaleString()} />
              <Stat label="Output tokens" value={(cost?.llm_output_tokens ?? 0).toLocaleString()} />
              <Stat label="Est. daily" value={formatUsd(cost?.estimated_daily_usd)} />
              <Stat label="Est. monthly" value={formatUsd(cost?.estimated_monthly_usd)} />
            </StatGrid>
          </Card>

          <Card title="Retrieval quality">
            <Callout tone="warn" icon={<AlertTriangle />}>
              {quality?.note ||
                "Recall@K / MRR / NDCG require a gold evaluation dataset and stay blank for production traffic."}
            </Callout>
            <StatGrid>
              <Stat label="Recall@5" value="—" />
              <Stat label="Recall@10" value="—" />
              <Stat label="Recall@20" value="—" />
              <Stat label="Precision@K" value="—" />
              <Stat label="MRR" value="—" />
              <Stat label="NDCG@10 (eval)" value="—" />
              <Stat label="Retrieval failure rate" value={formatPct(quality?.retrieval_failure_rate)} />
            </StatGrid>
          </Card>

          <Card title="Conversation memory">
            <StatGrid>
              <Stat
                label="Compaction events"
                value={String(memory?.total_compaction_events ?? 0)}
                icon={<Brain />}
              />
              <Stat
                label="Avg tokens before"
                value={
                  memory?.avg_tokens_before != null
                    ? String(Math.round(memory.avg_tokens_before))
                    : "—"
                }
              />
              <Stat
                label="Avg tokens after"
                value={
                  memory?.avg_tokens_after != null
                    ? String(Math.round(memory.avg_tokens_after))
                    : "—"
                }
              />
              <Stat
                label="Avg compression ratio"
                value={
                  memory?.avg_compression_ratio != null
                    ? memory.avg_compression_ratio.toFixed(2)
                    : "—"
                }
              />
              <Stat
                label="Avg summarizer latency"
                value={formatMs(memory?.avg_summarization_latency_ms)}
              />
              <Stat
                label="Compaction failure rate"
                value={formatPct(memory?.compaction_failure_rate)}
              />
            </StatGrid>
          </Card>

          <Card title="Reliability">
            <StatGrid>
              <Stat label="Successful" value={String(reliability?.successful_queries ?? 0)} />
              <Stat label="Failed" value={String(reliability?.failed_queries ?? 0)} />
              <Stat label="Partial" value={String(reliability?.partial_queries ?? 0)} />
              <Stat label="Bedrock failures" value={String(reliability?.bedrock_failures ?? 0)} />
              <Stat label="Embedding failures" value={String(reliability?.embedding_failures ?? 0)} />
              <Stat label="Hydration failures" value={String(reliability?.sql_hydration_failures ?? 0)} />
              <Stat label="LLM timeouts" value={String(reliability?.llm_timeouts ?? 0)} />
            </StatGrid>
          </Card>

          <div className="adm-grid-2">
            <Card title="Query volume">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.query_volume || []}
                  valueKey="count"
                  ariaLabel="Query volume"
                  formatValue={(n) => `${n} queries`}
                />
              </div>
            </Card>
            <Card title="Cost per day">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.cost_per_day || []}
                  valueKey="estimated_cost_usd"
                  ariaLabel="Daily cost"
                  formatValue={(n) => formatUsd(n)}
                />
              </div>
            </Card>
            <Card title="Avg latency">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.latency || []}
                  valueKey="avg_ms"
                  ariaLabel="Average latency"
                  formatValue={(n) => formatMs(n)}
                />
              </div>
            </Card>
            <Card title="p95 latency">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.latency || []}
                  valueKey="p95_ms"
                  ariaLabel="p95 latency"
                  formatValue={(n) => formatMs(n)}
                />
              </div>
            </Card>
            <Card title="Input tokens / day">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.tokens || []}
                  valueKey="input_tokens"
                  ariaLabel="Input tokens"
                  formatValue={(n) => n.toLocaleString()}
                />
              </div>
            </Card>
            <Card title="Output tokens / day">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.tokens || []}
                  valueKey="output_tokens"
                  ariaLabel="Output tokens"
                  formatValue={(n) => n.toLocaleString()}
                />
              </div>
            </Card>
            <Card title="Compaction frequency">
              <div className="adm-card__body--pad">
                <MetricBarChart
                  points={charts?.compaction_frequency || []}
                  valueKey="count"
                  ariaLabel="Compaction events"
                  formatValue={(n) => `${n} events`}
                />
              </div>
            </Card>
            <Card title="Stage latency averages">
              <div className="adm-card__body--pad adm-stack" style={{ gap: 8 }}>
                {stageRows.length === 0 ? (
                  <p className="adm-hint">No stage timings persisted yet.</p>
                ) : (
                  stageRows.map(([name, ms]) => (
                    <div
                      key={name}
                      style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}
                    >
                      <span>{name}</span>
                      <span className="adm-muted">{formatMs(ms)}</span>
                    </div>
                  ))
                )}
              </div>
            </Card>
          </div>

          <Card title="Error distribution">
            <div className="adm-card__body--pad adm-stack" style={{ gap: 8 }}>
              {(charts?.errors_by_stage || []).length === 0 ? (
                <p className="adm-hint">No failed traces in this window.</p>
              ) : (
                (charts?.errors_by_stage || []).map((row) => (
                  <div
                    key={row.stage}
                    style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}
                  >
                    <span>{row.stage}</span>
                    <span className="adm-muted">{row.count}</span>
                  </div>
                ))
              )}
            </div>
          </Card>

          <Card title="Single-document vs whole-corpus">
            <div className="adm-card__body--pad">
              <StatGrid>
                <Stat
                  label="Single-document"
                  value={String(charts?.single_vs_whole_corpus?.single_document ?? 0)}
                />
                <Stat
                  label="Whole-corpus"
                  value={String(charts?.single_vs_whole_corpus?.whole_corpus ?? 0)}
                />
              </StatGrid>
            </div>
          </Card>
        </>
      ) : null}
    </div>
  );
}
