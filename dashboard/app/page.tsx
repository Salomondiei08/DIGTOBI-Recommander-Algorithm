import React from "react";
import { Card, CardContent, CardHeader, CardTitle } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { LineChartCard, BarChartCard } from "../components/ui/charts";
import { loadEvaluation, loadHistory, loadSpeedup } from "../lib/data";

export const dynamic = "force-dynamic";
export const revalidate = 0;

export default function Page() {
  const evalData = loadEvaluation();
  const history = loadHistory();
  const speed = loadSpeedup();

  const digtobiMetrics = evalData["digtobi"] || {};
  const hot = evalData["hotdigg"] || {};

  const trainingPoints = history.map((h) => ({ x: h.iteration, y: h.log_likelihood }));
  const speedBars = speed.length > 0 ? speed.map((s) => ({ label: `${s.workers}x`, value: s.speedup })) : [];
  const maxSpeed = speed.length ? Math.max(...speed.map((s) => s.speedup || 0)) : 0;
  const maxEff = speed.length ? Math.max(...speed.map((s) => s.efficiency || 0)) : 0;
  const timingRows = speed.map((s) => ({
    workers: s.workers,
    total: s.total_time ?? 0,
    speedup: s.speedup ?? 0,
  }));

  return (
    <main className="layout">
      <div className="topbar">
        <div style={{ display: "grid", gap: 6 }}>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>DIGTOBI</div>
          <div style={{ fontSize: 24, fontWeight: 800, letterSpacing: -0.4 }}>Dashboard</div>
        </div>
        <button className="accent-btn">Refresh data</button>
      </div>

      <div className="grid" style={{ gap: 18 }}>
        <section className="grid grid-3">
          <MetricCard title="Precision@K" value={(digtobiMetrics.precision ?? 0).toFixed(3)} />
          <MetricCard title="Recall@K" value={(digtobiMetrics.recall ?? 0).toFixed(3)} />
          <MetricCard title="Weighted" value={(digtobiMetrics.weighted_precision ?? 0).toFixed(3)} />
        </section>

        <LineChartCard title="Training Log-Likelihood" points={trainingPoints} />

        <section className="grid grid-3">
          <Card>
            <CardHeader>
              <CardTitle>Baseline vs DIGTOBI</CardTitle>
            </CardHeader>
            <CardContent style={{ display: "grid", gap: 10 }}>
              <MetricRow label="DIGTOBI Precision" value={digtobiMetrics.precision ?? 0} />
              <MetricRow label="HOTDIGG Precision" value={hot.precision ?? 0} />
              <MetricRow label="DIGTOBI Recall" value={digtobiMetrics.recall ?? 0} />
              <MetricRow label="HOTDIGG Recall" value={hot.recall ?? 0} />
            </CardContent>
          </Card>

          <BarChartCard title="Parallelization Speedup" bars={speedBars} />

          <Card>
            <CardHeader>
              <CardTitle>Scaling Snapshot</CardTitle>
            </CardHeader>
            <CardContent style={{ display: "grid", gap: 8 }}>
              {timingRows.length === 0 && <div style={{ color: "var(--muted)" }}>Run benchmark_parallelization.py to populate.</div>}
              {timingRows.length > 0 && (
                <div style={{ display: "grid", gap: 6 }}>
                  {timingRows.map((row) => (
                    <div key={row.workers} style={{ display: "flex", justifyContent: "space-between", color: "#ffffff" }}>
                      <span>{row.workers} workers</span>
                      <span style={{ display: "flex", gap: 12 }}>
                        <span>{row.speedup.toFixed(2)}x</span>
                        <span>{row.total.toFixed(1)}s</span>
                      </span>
                    </div>
                  ))}
                  <div style={{ color: "var(--muted)", fontSize: 13 }}>
                    Max speedup: {maxSpeed.toFixed(2)} | Max efficiency: {maxEff.toFixed(2)}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </section>
      </div>
    </main>
  );
}

function MetricCard({ title, value }: { title: string; value: string }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent style={{ fontSize: 32, fontWeight: 800 }}>{value}</CardContent>
    </Card>
  );
}

function MetricRow({ label, value }: { label: string; value: number }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 8, alignItems: "center" }}>
      <span style={{ color: "var(--muted)" }}>{label}</span>
      <Badge variant="outline">{value.toFixed(3)}</Badge>
    </div>
  );
}
