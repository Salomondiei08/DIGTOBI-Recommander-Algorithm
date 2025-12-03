import React from "react";
import { Card, CardHeader, CardTitle, CardContent } from "./card";

type Point = { x: number; y: number };

export const LineChartCard: React.FC<{ title: string; points: Point[] }> = ({ title, points }) => {
  const height = 220;
  const width = 620;
  if (points.length === 0) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>{title}</CardTitle>
        </CardHeader>
        <CardContent style={{ color: "var(--muted)" }}>No data</CardContent>
      </Card>
    );
  }
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const pad = 16;
  const scaleX = (x: number) => pad + ((x - minX) / (maxX - minX || 1)) * (width - pad * 2);
  const scaleY = (y: number) => height - pad - ((y - minY) / (maxY - minY || 1)) * (height - pad * 2);
  const path = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${scaleX(p.x).toFixed(2)} ${scaleY(p.y).toFixed(2)}`)
    .join(" ");
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`}>
          <path d={path} fill="none" stroke="var(--accent)" strokeWidth={3} strokeLinecap="round" />
          {points.map((p, i) => (
            <circle
              key={i}
              cx={scaleX(p.x)}
              cy={scaleY(p.y)}
              r={4}
              fill="var(--accent)"
              title={`Iter ${p.x}: ${p.y.toFixed(3)}`}
            />
          ))}
        </svg>
      </CardContent>
    </Card>
  );
};

export const BarChartCard: React.FC<{ title: string; bars: { label: string; value: number }[] }> = ({ title, bars }) => {
  const height = 200;
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        {bars.length === 0 ? (
          <div style={{ color: "var(--muted)" }}>No data</div>
        ) : (
          <div style={{ display: "grid", gap: 12, gridTemplateColumns: `repeat(${bars.length}, minmax(0,1fr))`, alignItems: "end" }}>
            {bars.map((b) => {
              const max = Math.max(...bars.map((x) => x.value));
              const h = max === 0 ? 0 : (b.value / max) * height;
              return (
                <div key={b.label} style={{ display: "grid", gap: 6, justifyItems: "center" }}>
                  <div
                    style={{
                      width: "100%",
                      height: h,
                      background: "var(--accent)",
                      borderRadius: 12,
                      boxShadow: "0 10px 30px rgba(31,209,130,0.25)",
                    }}
                    title={`${b.label}: ${b.value.toFixed(3)}`}
                  />
                  <div style={{ fontSize: 12, color: "var(--muted)" }}>{b.label}</div>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
};
