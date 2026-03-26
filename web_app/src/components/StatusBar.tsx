import { useEffect, useMemo, useRef, useState } from "react";
import { useAppState } from "../store";

const EMA_ALPHA = 0.25;

interface Sample {
  ts: number;
  pct: number;
}

export default function StatusBar() {
  const { running, progress, statusText, deviceInfo } = useAppState();
  const isRunning = running !== "idle";

  const runStartRef = useRef<number | null>(null);
  const samplesRef = useRef<Sample[]>([]);
  const rateRef = useRef<number | null>(null);
  const [tick, setTick] = useState(0);
  const [autoInfo, setAutoInfo] = useState<string | null>(null);

  // Reset on run start / stop
  useEffect(() => {
    if (isRunning && runStartRef.current === null) runStartRef.current = Date.now();
    if (!isRunning) {
      runStartRef.current = null;
      samplesRef.current = [];
      rateRef.current = null;
      setAutoInfo(null);
    }
  }, [isRunning]);

  // 1-second tick for elapsed time
  useEffect(() => {
    if (!isRunning) return;
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [isRunning]);

  // Capture auto-detected parameters when they arrive
  useEffect(() => {
    if (progress?.autoParams) {
      const p = progress.autoParams;
      setAutoInfo(`epochs=${p.epochs} batch=${p.batchSize} lr=${p.lr.toFixed(6)} workers=${p.workers}`);
    }
  }, [progress]);

  // Track rate from progress samples
  useEffect(() => {
    if (!progress || progress.total <= 0 || progress.done <= 0) return;
    const pct = Math.min(99, Math.max(0, (progress.done / progress.total) * 100));
    const now = Date.now();
    const win = samplesRef.current;
    if (win.length === 0 || pct > win[win.length - 1].pct) {
      win.push({ ts: now, pct });
      samplesRef.current = win.filter((s) => s.ts >= now - 60_000).slice(-16);
    }
    const w = samplesRef.current;
    if (w.length >= 2) {
      const dPct = w[w.length - 1].pct - w[0].pct;
      const dSec = (w[w.length - 1].ts - w[0].ts) / 1000;
      if (dSec > 0.5 && dPct > 0) {
        const rate = dPct / dSec;
        rateRef.current =
          rateRef.current === null
            ? rate
            : EMA_ALPHA * rate + (1 - EMA_ALPHA) * rateRef.current;
      }
    }
  }, [progress]);

  const timing = useMemo(() => {
    if (!isRunning || !runStartRef.current) return null;
    void tick;
    const elapsed = Math.max(1, (Date.now() - runStartRef.current) / 1000);
    const win = samplesRef.current;
    if (win.length > 0 && progress && progress.total > 0) {
      const pct = win[win.length - 1].pct;
      const rate = rateRef.current;
      const eta =
        rate && rate > 0
          ? (100 - pct) / rate
          : pct > 0
            ? elapsed * ((100 - pct) / pct)
            : 0;
      return { percent: pct, elapsed, eta: Math.max(0, eta) };
    }
    return { percent: -1, elapsed, eta: 0 };
  }, [isRunning, progress, running, tick]);

  const indet = timing !== null && timing.percent < 0;
  const isTraining = running === "train" && progress?.epoch != null;

  return (
    <footer className="flex items-center h-8 px-3 bg-surface-900 border-t border-surface-700 shrink-0 gap-2">
      {/* Status dot + text */}
      <div className="flex items-center gap-1.5 shrink-0">
        <span
          className={`w-2 h-2 rounded-full ${isRunning ? "bg-amber-400 animate-pulse" : "bg-emerald-400"}`}
        />
        <span
          className="text-[11px] text-surface-400 truncate max-w-[260px]"
          title={statusText}
        >
          {statusText}
        </span>
      </div>

      {/* Progress section */}
      {isRunning && timing && (
        <div className="flex items-center gap-2 flex-1 min-w-0">
          {/* Progress bar */}
          <div
            className={`progress-bar flex-1 max-w-[220px]${indet ? " progress-indeterminate" : ""}`}
          >
            {!indet && (
              <div
                className="progress-fill"
                style={{ width: `${Math.round(timing.percent)}%` }}
              />
            )}
            {indet && <div className="progress-fill" style={{ width: "100%" }} />}
          </div>

          {/* Percentage + ETA */}
          <span className="text-[10px] text-surface-500 whitespace-nowrap shrink-0">
            {indet
              ? fmt(timing.elapsed)
              : `${Math.round(timing.percent)}%  ETA ${fmt(timing.eta)}`}
          </span>

          {/* Epoch info (training only) */}
          {isTraining && progress?.epoch != null && progress?.totalEpochs != null && (
            <span className="text-[10px] text-primary-400 whitespace-nowrap shrink-0 font-medium">
              Epoch {progress.epoch}/{progress.totalEpochs}
            </span>
          )}

          {/* Batch info */}
          {progress?.batchDone != null && progress?.batchTotal != null && (
            <span className="text-[10px] text-surface-500 whitespace-nowrap shrink-0">
              batch {progress.batchDone}/{progress.batchTotal}
            </span>
          )}

          {/* Loss values (training only) */}
          {isTraining && progress?.trainLoss != null && (
            <span className="text-[10px] text-surface-500 whitespace-nowrap shrink-0">
              loss: {progress.trainLoss.toFixed(4)}
              {progress.valLoss != null && (
                <> / val: {progress.valLoss.toFixed(4)}</>
              )}
            </span>
          )}

          {/* Auto-detected params (shown once during init) */}
          {running === "train" && autoInfo && !isTraining && (
            <span className="text-[10px] text-primary-400/80 whitespace-nowrap shrink-0">
              {autoInfo}
            </span>
          )}

          {/* Non-training message */}
          {!isTraining && progress?.message && !progress.autoParams && (
            <span className="text-[10px] text-surface-500 truncate max-w-[200px]">
              {progress.message}
            </span>
          )}

          {/* Elapsed */}
          <span className="text-[10px] text-surface-600 whitespace-nowrap shrink-0">
            {fmt(timing.elapsed)}
          </span>
        </div>
      )}

      <div className="flex-1" />

      {/* Auto-detected params info (persists during training) */}
      {running === "train" && autoInfo && isTraining && (
        <span className="text-[10px] text-surface-600 whitespace-nowrap shrink-0" title={`Auto: ${autoInfo}`}>
          [{autoInfo}]
        </span>
      )}

      {/* Device info */}
      {deviceInfo && (
        <span className="text-[10px] text-surface-500 shrink-0">
          {deviceInfo.cuda ? deviceInfo.gpuName : "CPU"}
        </span>
      )}

      {/* Running step label */}
      {isRunning && (
        <span className="text-[10px] text-amber-400/80 uppercase tracking-wider shrink-0">
          {running}
        </span>
      )}
    </footer>
  );
}

function fmt(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${ss}s`;
  return `${ss}s`;
}
