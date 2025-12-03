import fs from "fs";
import path from "path";

type HistoryPoint = { iteration: number; log_likelihood: number };
type SpeedRow = { workers: number; total_time: number; speedup: number; efficiency: number; avg_iter_time: number };

const root = process.cwd();

function readJSON<T>(p: string, fallback: T): T {
  try {
    const resolved = path.resolve(root, p);
    const data = fs.readFileSync(resolved, "utf-8");
    return JSON.parse(data) as T;
  } catch {
    return fallback;
  }
}

export function loadEvaluation() {
  return readJSON<Record<string, Record<string, number>>>("../artifacts/evaluation.json", {});
}

export function loadHistory(): HistoryPoint[] {
  try {
    const csv = fs.readFileSync(path.resolve(root, "../artifacts/training_history.csv"), "utf-8");
    const lines = csv.trim().split("\n").slice(1);
    return lines.map((line) => {
      const [iteration, loglik] = line.split(",");
      return { iteration: Number(iteration), log_likelihood: Number(loglik) };
    });
  } catch {
    return [];
  }
}

export function loadSpeedup(): SpeedRow[] {
  try {
    const csv = fs.readFileSync(path.resolve(root, "../results/parallelization/speedup.csv"), "utf-8");
    const [header, ...rows] = csv.trim().split("\n");
    const idx = header.split(",").reduce<Record<string, number>>((acc, key, i) => {
      acc[key] = i;
      return acc;
    }, {});
    return rows.map((row) => {
      const cols = row.split(",");
      return {
        workers: Number(cols[idx["workers"]]),
        total_time: Number(cols[idx["total_time"]]),
        speedup: Number(cols[idx["speedup"]]),
        efficiency: Number(cols[idx["efficiency"]]),
        avg_iter_time: Number(cols[idx["avg_iter_time"]]),
      };
    });
  } catch {
    return [];
  }
}

export function loadRawTimes(): any[] {
  return readJSON<any[]>("../results/parallelization/raw_times.json", []);
}
