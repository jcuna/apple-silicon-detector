import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutDashboard,
  Scan,
  Activity,
  ScrollText,
  Stethoscope,
  Settings2,
  LockKeyhole,
  LockKeyholeOpen,
  ScanFace,
  ScanLine,
  ArrowUpRight,
  ChevronRight,
  RefreshCw,
  Cpu,
  MemoryStick,
  Clock3,
  Search,
  Download,
  Pause,
  Play,
  RotateCw,
  Server,
  Menu,
  X,
  Monitor,
} from "lucide-react";
import { Button, Modal } from "./ui";
import {
  Plot,
  ids,
  names,
  colors,
  type Key,
  type Metric,
  type Point,
} from "./chart";
import "./styles.css";

type Settings = {
  retention: number;
  interval: number;
  monitor_frigate: boolean;
};
type Worker = {
  name: Key;
  model: string;
  online: boolean;
  pid: number | null;
  uptime: number;
  cpu: number;
  mem: number;
  rate: number;
  secondary?: Worker;
  primary_online?: boolean;
  telemetry?: boolean;
  port: number;
  runs: number;
  exit?: string;
  release?: string;
  sha?: string;
  native?: boolean;
  last?: { at: number; ms: number };
};
type Log = { at: string; worker: Key; level: string; text: string };
type Snapshot = {
  at: number;
  chip: string;
  hostname: string;
  admin: boolean;
  lan: boolean;
  storage_error: boolean;
  settings: Settings;
  logs: Log[];
  workers: Record<Key, Worker>;
  system: {
    used: number;
    total: number;
    ram: number;
    cpu: number;
    cores: number;
    uptime: number;
  };
  frigate: {
    status: string;
    ms?: number;
    face?: number;
    cameras?: number;
    skipped?: number;
    processed?: number;
    incoming?: number;
    detector_count?: number;
    storage_error?: boolean;
    fps?: number;
    version?: string;
  };
};
type Stat = {
  n: number;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  stages: (number | null)[];
  overlap: number;
  busy: number | null;
  solo: number | null;
};
type History = {
  stats: Record<Key, Stat>;
  series: Point[];
  events: { at: number; status: string; pid: number; worker: Key }[];
  window: string;
};
const pages = {
  Overview: LayoutDashboard,
  Detectors: Scan,
  Performance: Activity,
  Logs: ScrollText,
  Diagnostics: Stethoscope,
  Settings: Settings2,
};
type Page = keyof typeof pages;
const routes = Object.keys(pages) as Page[];
const titles = {
  Overview: "Overview",
  Detectors: "Detectors",
  Performance: "Performance",
  Logs: "Live logs",
  Diagnostics: "Diagnostics",
  Settings: "Settings",
};
const ranges = {
  live: "Live",
  "1h": "1 hour",
  "24h": "24 hours",
  "7d": "7 days",
};
const fmt = (n?: number | null, dec = 1) => (n == null ? "—" : n.toFixed(dec));
const time = (n: number) =>
  new Date(n * 1000).toLocaleTimeString([], { hour12: false });
function duration(n: number) {
  let d = Math.floor(n / 86400),
    h = Math.floor(n / 3600) % 24,
    m = Math.floor(n / 60) % 60;
  return d
    ? d + "d " + h + "h"
    : h
      ? h + "h " + m + "m"
      : m
        ? m + "m"
        : Math.floor(n) + "s";
}
function route(): Page {
  return (
    routes.find((p) => location.hash === "#" + p.toLowerCase()) || "Overview"
  );
}
function go(p: Page) {
  location.hash = p.toLowerCase();
}
function Badge({ good = true, text }: { good?: boolean; text: string }) {
  return (
    <span className={"badge " + (good ? "ok" : "warn")}>
      <i />
      {text}
    </span>
  );
}
function Mark({ id }: { id: Key }) {
  const Icon = id === "yolo" ? ScanLine : ScanFace;
  return (
    <div className={"tile " + id}>
      <Icon size={22} />
    </div>
  );
}
function Info({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="info">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
function WorkerCard({
  w,
  h,
  range,
  show,
}: {
  w: Worker;
  h?: History;
  range: string;
  show: () => void;
}) {
  const k = w.name,
    stat = h?.stats[k];
  return (
    <article className={"card worker " + k}>
      <div className="row">
        <Mark id={k} />
        <div className="grow">
          <h2>{names[k]}</h2>
          <small>
            {w.secondary
              ? "Object detection · 2 workers"
              : k === "yolo"
                ? "Object detection"
                : "Face recognition"}
          </small>
        </div>
        <Badge
          good={w.online}
          text={
            w.online
              ? "Running"
              : w.secondary && (w.primary_online || w.secondary.online)
                ? "Degraded"
                : w.pid
                  ? "Starting"
                  : "Offline"
          }
        />
        <Button
          size="icon"
          variant="ghost"
          aria-label={"View " + names[k]}
          onClick={show}
        >
          <ArrowUpRight size={17} />
        </Button>
      </div>
      <div className="row numbers">
        <div>
          <span className="smallcap">Median latency</span>
          <div className="big">
            {fmt(stat?.p50)} <em>ms</em>
          </div>
        </div>
        <Plot only={k} data={h?.series || []} metric="ms" range={range} />
      </div>
      <div className="cardfoot">
        <div>
          <span>Throughput</span>
          <b>
            {fmt(w.rate)} <em>req/s</em>
          </b>
        </div>
        <div>
          <span>CPU</span>
          <b>
            {fmt(w.cpu)}
            <em>%</em>
          </b>
        </div>
        <div>
          <span>Memory</span>
          <b>
            {fmt(w.mem, 0)} <em>MB</em>
          </b>
        </div>
      </div>
    </article>
  );
}
function Chart({ h, range }: { h?: History; range: string }) {
  const [metric, setMetric] = useState<Metric>("ms");
  const measures = {
    ms: "Inference latency",
    rate: "Throughput",
    cpu: "Worker CPU",
    mem: "Worker memory",
  };
  return (
    <article className="card chart">
      <div className="row">
        <h2 className="grow">{measures[metric]}</h2>
        <select
          aria-label="Chart metric"
          value={metric}
          onChange={(e) => setMetric(e.target.value as Metric)}
        >
          {Object.entries({
            ms: "Latency (ms)",
            rate: "Requests/s",
            cpu: "CPU (%)",
            mem: "Memory (MB)",
          }).map(([k, n]) => (
            <option key={k} value={k}>
              {n}
            </option>
          ))}
        </select>
      </div>
      <div className="legend">
        {ids.map((k) => (
          <span key={k}>
            <i style={{ background: colors[k] }} />
            {names[k]}
          </span>
        ))}
      </div>
      <Plot metric={metric} data={h?.series || []} range={range} />
    </article>
  );
}
function Host({ s }: { s: Snapshot }) {
  const sys = s.system;
  return (
    <article className="card host">
      <div className="row">
        <h2 className="grow">Host resources</h2>
        <Monitor size={18} className="text-muted" />
      </div>
      <div className="machine">
        {s.chip} · {sys.cores} cores
      </div>
      {[
        ["CPU usage", sys.cpu, Cpu],
        ["Memory", sys.ram, MemoryStick],
      ].map(([label, val, Icon]) => {
        const Glyph = Icon as typeof Cpu;
        return (
          <div className="gauge" key={String(label)}>
            <div className="row">
              <Glyph size={16} />
              <span className="grow">{String(label)}</span>
              <strong>{fmt(+val)}%</strong>
            </div>
            <div className="track">
              <div style={{ width: val + "%" }} />
            </div>
          </div>
        );
      })}
      <small>
        {sys.used} GB of {sys.total} GB memory used
      </small>
      <div className="row hosttime">
        <Clock3 size={16} />
        <span className="grow">System uptime</span>
        <strong>{duration(sys.uptime)}</strong>
      </div>
    </article>
  );
}
function Logs({ logs, preview = false }: { logs: Log[]; preview?: boolean }) {
  const [filter, setFilter] = useState(""),
    [worker, setWorker] = useState(""),
    [level, setLevel] = useState(""),
    [held, hold] = useState<Log[] | null>(null);
  const rows = preview
    ? logs.slice(0, 5)
    : (held || logs).filter(
        (r) =>
          (!worker || r.worker === worker) &&
          (!level || r.level === level) &&
          r.text.toLowerCase().includes(filter.toLowerCase()),
      );
  function save() {
    const url = URL.createObjectURL(
      new Blob(
        [
          rows
            .map((r) => [r.at, r.worker, r.level, r.text].join(" "))
            .join("\n"),
        ],
        { type: "text/plain" },
      ),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "detector-console.log";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  return (
    <article className="card logs">
      {preview ? (
        <div className="row">
          <h2 className="grow">Recent logs</h2>
          <Button
            size="sm"
            className="text-accent"
            variant="ghost"
            onClick={() => go("Logs")}
          >
            View all logs <ChevronRight size={15} />
          </Button>
        </div>
      ) : (
        <div className="row tools">
          <div className="search">
            <Search size={16} />
            <input
              aria-label="Search logs"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Search messages"
            />
          </div>
          <select
            aria-label="Worker"
            value={worker}
            onChange={(e) => setWorker(e.target.value)}
          >
            <option value="">All workers</option>
            {ids.map((k) => (
              <option key={k} value={k}>
                {names[k]}
              </option>
            ))}
          </select>
          <select
            aria-label="Level"
            value={level}
            onChange={(e) => setLevel(e.target.value)}
          >
            <option value="">All levels</option>
            {["INFO", "WARNING", "ERROR", "DEBUG", "CRITICAL"].map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <Button onClick={() => hold(held ? null : logs)}>
            {held ? <Play size={15} /> : <Pause size={15} />}
            {held ? "Resume" : "Pause"}
          </Button>
          <Button onClick={save} disabled={!rows.length}>
            <Download size={15} />
            Export
          </Button>
        </div>
      )}
      {!preview && (
        <p className="text-muted text-xs mb-4">
          {rows.length} matching lines from the latest 400 entries ·{" "}
          {held ? "Paused" : "Streaming"}
        </p>
      )}
      <div className="loglist">
        {rows.map((r, i) => (
          <div className="logline" key={i}>
            <time title={r.at}>{preview ? r.at.slice(11) : r.at.slice(5)}</time>
            <b style={{ color: colors[r.worker] }}>{names[r.worker]}</b>
            <span className={r.level}>{r.level}</span>
            <code>{r.text}</code>
          </div>
        ))}
      </div>
      {!rows.length && <p className="empty">No log entries to show</p>}
    </article>
  );
}
function Performance({ h }: { h?: History }) {
  return (
    <>
      <div className="twocol">
        {ids.map((k) => {
          const d = h?.stats[k];
          return (
            <article key={k} className="card">
              <div className="row">
                <Mark id={k} />
                <h2 className="grow">{names[k]}</h2>
                <small>{d?.n ?? 0} requests</small>
              </div>
              <div className="percentiles">
                {(["p50", "p95", "p99"] as const).map((p) => (
                  <div key={p}>
                    {p.toUpperCase()}
                    <b>{fmt(d?.[p])} ms</b>
                  </div>
                ))}
              </div>
              <h3>Average time per stage</h3>
              {["Decode & normalize", "Model inference", "Post-processing"].map(
                (label, i) => (
                  <Info
                    key={label}
                    label={label}
                    value={fmt(d?.stages[i], 2) + " ms"}
                  />
                ),
              )}
              <h3>Shared compute</h3>
              <Info label="Overlapping requests" value={d?.overlap ?? 0} />
              <Info label="Mean latency alone" value={fmt(d?.solo) + " ms"} />
              <Info
                label="Mean latency during overlap"
                value={fmt(d?.busy) + " ms"}
              />
            </article>
          );
        })}
      </div>
      <p className="note">
        Worker latency excludes transport. Overlap means both workers ran
        inference at the same time. The live window covers five minutes. An em
        dash means no samples.
      </p>
    </>
  );
}
type Operation = { key: Key; action: "restart" | "benchmark" };
function Preferences({
  s,
  post,
  unlock,
}: {
  s: Snapshot;
  post: (p: Settings) => void;
  unlock: () => void;
}) {
  const [prefs, set] = useState(s.settings);
  return (
    <article className="card prefs">
      <h2>Monitoring</h2>
      <p className="note">
        The console collects metrics independently of your detectors. Samples
        contain timing and resource data only.
      </p>
      <label>
        Sample interval
        <select
          value={prefs.interval}
          onChange={(e) => set({ ...prefs, interval: +e.target.value })}
        >
          {[2, 3, 5, 10, 15, 30].map((n) => (
            <option key={n} value={n}>
              {n} seconds
            </option>
          ))}
        </select>
      </label>
      <label>
        Keep history for
        <select
          value={prefs.retention}
          onChange={(e) => set({ ...prefs, retention: +e.target.value })}
        >
          {[1, 3, 7, 14, 30].map((n) => (
            <option key={n} value={n}>
              {n} days
            </option>
          ))}
        </select>
      </label>
      <label>
        Poll Frigate every 30 seconds
        <input
          type="checkbox"
          checked={prefs.monitor_frigate}
          onChange={(e) => set({ ...prefs, monitor_frigate: e.target.checked })}
        />
      </label>
      <Info
        label="Network access"
        value={s.lan ? "Authenticated HTTPS" : "Localhost only"}
      />
      <p className="note">
        Reducing retention removes older samples on the next collection. Network
        binding is managed by the service installer.
      </p>
      <Button
        variant="default"
        onClick={() => (s.admin ? post(prefs) : unlock())}
      >
        {s.admin ? "Save settings" : "Unlock settings"}
      </Button>
    </article>
  );
}

function App() {
  const [page, setPage] = useState(route),
    [menu, toggle] = useState(false),
    [s, set] = useState<Snapshot>(),
    [range, setRange] = useState("live"),
    [hist, history] = useState<History>(),
    [connected, link] = useState(false),
    [login, unlock] = useState(false),
    [required, requireLogin] = useState(false),
    [op, confirm] = useState<Operation>(),
    [progress, busy] = useState(false),
    [msg, notify] = useState(""),
    [error, fail] = useState(""),
    [nonce, reload] = useState(0),
    [check, run] = useState(0);
  const token = useRef<HTMLInputElement>(null);
  const h = hist?.window === range ? hist : undefined;
  useEffect(() => {
    function change() {
      setPage(route());
      toggle(false);
      window.scrollTo(0, 0);
    }
    addEventListener("hashchange", change);
    return () => removeEventListener("hashchange", change);
  }, []);
  useEffect(() => {
    let disposed = false,
      ws: WebSocket | undefined,
      timer: number;
    function retry() {
      if (!disposed) {
        link(false);
        timer = window.setTimeout(start, 3000);
      }
    }
    async function start() {
      try {
        const res = await fetch("/api/status");
        if (disposed) return;
        if (res.status === 401) {
          set(undefined);
          history(undefined);
          requireLogin(true);
          return;
        }
        if (!res.ok) throw Error();
        const snap = await res.json();
        if (disposed) return;
        if (snap.at) set(snap);
        ws = new WebSocket(
          (location.protocol === "https:" ? "wss" : "ws") +
            "://" +
            location.host +
            "/api/live",
        );
        ws.onmessage = (e) => {
          if (disposed) return;
          const data = JSON.parse(e.data);
          if (data.at) {
            set(data);
            link(true);
          }
        };
        ws.onclose = retry;
      } catch {
        retry();
      }
    }
    start();
    return () => {
      disposed = true;
      clearTimeout(timer);
      ws?.close();
    };
  }, [nonce]);
  useEffect(() => {
    if (!s?.at) return;
    const controller = new AbortController();
    fetch("/api/history/" + range, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then(history)
      .catch(() => {
        if (!controller.signal.aborted) notify("History unavailable");
      });
    return () => controller.abort();
  }, [range, s?.at, nonce]);
  useEffect(() => {
    if (!msg) return;
    const id = setTimeout(() => notify(""), 8000);
    return () => clearTimeout(id);
  }, [msg]);
  async function post(path: string, data: unknown = {}, text = "") {
    busy(true);
    fail("");
    try {
      const res = await fetch("/api/" + path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      if (res.status === 401 && path !== "login") {
        confirm(undefined);
        unlock(true);
        return;
      }
      const out = await res.json();
      if (!res.ok)
        throw Error(
          typeof out.detail === "string"
            ? out.detail
            : "Could not complete the request",
        );
      if (path === "login") {
        unlock(false);
        requireLogin(false);
      }
      if (path === "logout") {
        if (s?.lan) {
          set(undefined);
          history(undefined);
          requireLogin(true);
        }
      }
      confirm(undefined);
      notify(out.message || text);
      reload((n) => n + 1);
    } catch (err) {
      let m = err instanceof Error ? err.message : "Request failed";
      fail(m);
      if (!login && !required && !op) notify(m);
    } finally {
      busy(false);
    }
  }
  const signIn = (login || required) && (
    <Modal
      title={required ? "Sign in to Detector Console" : "Unlock controls"}
      description="Enter the local admin token to manage these workers. Your session lasts one hour."
      close={() => {
        unlock(false);
        fail("");
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault();
          post(
            "login",
            { token: token.current?.value.trim() },
            "Controls unlocked",
          );
        }}
      >
        <input
          placeholder="Admin token"
          type="password"
          aria-label="Admin token"
          ref={token}
          required
          className="w-full"
          autoComplete="current-password"
        />
        <p className="note break-words">
          On the Mac, open{" "}
          <code>~/Library/Application Support/DetectorConsole/admin.token</code>
        </p>
        {error && <p className="text-red-300 mb-3">{error}</p>}
        <Button variant="default" disabled={progress} className="w-full">
          Unlock controls
        </Button>
      </form>
    </Modal>
  );
  if (!s)
    return (
      <div className="h-screen grid place-content-center justify-items-center gap-4">
        <img src="/mark.svg" width="42" />
        <h2>Detector Console</h2>
        {signIn || (
          <p className="text-muted">Connecting to the local service…</p>
        )}
      </div>
    );
  const good = ids.every((k) => s.workers[k].online);
  const f = s.frigate;
  function action(k: Key, a: Operation["action"]) {
    fail("");
    if (!s?.admin) unlock(true);
    else confirm({ key: k, action: a });
  }
  const list = ids.map((k) => {
    const w = s.workers[k];
    return (
      <article id={k} key={k} className={"card detail " + k}>
        <div className="row">
          <Mark id={k} />
          <h2 className="grow">{names[k]}</h2>
          <Badge good={w.online} text={w.online ? "Running" : "Offline"} />
        </div>
        <h3>Model</h3>
        <Info label="Weights" value={w.model} />
        <Info
          label="Configured runtime"
          value={w.native ? "Direct CoreML preferred" : "ONNX Runtime · CoreML"}
        />
        <Info
          label="Input"
          value={(k === "yolo" ? "640 × 640" : "112 × 112") + " · float32"}
        />
        <Info
          label="SHA-256"
          value={<code title={w.sha}>{w.sha?.slice(0, 16) || "—"}</code>}
        />
        <h3>{w.secondary ? "Primary service" : "Service"}</h3>
        <Info label="Release" value={w.release || "—"} />
        <Info label="Local port" value={w.port} />
        <Info label="PID" value={w.pid || "—"} />
        <Info label="Uptime" value={w.pid ? duration(w.uptime) : "—"} />
        <Info label="Launches" value={w.runs} />
        <Info label="Last exit" value={w.exit || "—"} />
        {w.secondary && (
          <>
            <Info
              label="Primary listener"
              value={w.primary_online ? "Online" : "Offline"}
            />
            <h3>Secondary service</h3>
            <Info label="Release" value={w.secondary.release || "—"} />
            <Info label="Local port" value={w.secondary.port} />
            <Info label="PID" value={w.secondary.pid || "—"} />
            <Info
              label="Secondary listener"
              value={w.secondary.online ? "Online" : "Offline"}
            />
            <Info
              label="Weights"
              value={
                !w.secondary.sha || !w.sha
                  ? "Unavailable"
                  : w.secondary.sha === w.sha
                    ? "Match primary"
                    : "Mismatch"
              }
            />
            <h3>Combined activity</h3>
          </>
        )}
        <Info
          label="Last request"
          value={
            w.last ? time(w.last.at) + " · " + w.last.ms + " ms" : "No samples"
          }
        />
        <div className="row tools mt-5">
          <Button disabled={!w.online} onClick={() => action(k, "benchmark")}>
            <Activity size={15} />
            {w.secondary ? "Benchmark primary" : "Benchmark"}
          </Button>
          <Button onClick={() => action(k, "restart")}>
            <RotateCw size={15} />
            {w.secondary ? "Restart primary" : "Restart"}
          </Button>
        </div>
      </article>
    );
  });
  return (
    <div className="shell">
      {menu && (
        <button
          className="scrim"
          aria-label="Close menu"
          onClick={() => toggle(false)}
        />
      )}
      <aside className={menu ? "open" : ""}>
        <div className="brand">
          <img width="35" src="/mark.svg" />
          <div>
            Detector<span>Console</span>
          </div>
          <button className="mobile ml-auto" onClick={() => toggle(false)}>
            <X />
          </button>
        </div>
        <div className="navtitle">Workspace</div>
        {routes.map((p, i) => {
          const Icon = pages[p];
          return (
            <React.Fragment key={p}>
              {i === 4 && <div className="navtitle">System</div>}
              <a
                className={"nav " + (page === p ? "active" : "")}
                aria-current={page === p ? "page" : undefined}
                href={"#" + p.toLowerCase()}
                onClick={() => toggle(false)}
              >
                <Icon size={18} />
                {p}
                {p === "Detectors" && <span className="count">2</span>}
              </a>
            </React.Fragment>
          );
        })}
        <div className="mt-auto">
          <div className="sideinfo">
            <div className="row">
              <span className={"dot " + (good ? "" : "warn")} />
              {good ? "All systems online" : "Check detectors"}
            </div>
            <small>
              {ids.filter((k) => s.workers[k].online).length} of 2 workers
              running
            </small>
          </div>
          <div className="row device">
            <div className="deviceicon">
              <Monitor size={17} />
            </div>
            <div>
              <b>{s.hostname.split(".")[0]}</b>
              <small>{s.chip}</small>
            </div>
          </div>
        </div>
      </aside>
      <main>
        <header>
          <button
            className="mobile"
            aria-label="Open menu"
            onClick={() => toggle(true)}
          >
            <Menu size={21} />
          </button>
          <div className="crumb">
            <Server size={16} /> Local host <ChevronRight size={14} />
            <span>{page}</span>
          </div>
          <div className="grow" />
          <span className={"live " + (connected ? "" : "warn")}>
            <i />
            {connected ? "Live" : "Reconnecting"}
          </span>
          <time>{time(s.at)}</time>
          <Button
            variant="ghost"
            size="icon"
            aria-label="Refresh"
            onClick={() => reload((n) => n + 1)}
          >
            <RefreshCw size={15} />
          </Button>
          <span className="rule" />
          <Button
            size="sm"
            onClick={() => {
              fail("");
              s.admin ? post("logout", {}, "Controls locked") : unlock(true);
            }}
          >
            {s.admin ? (
              <LockKeyholeOpen size={14} />
            ) : (
              <LockKeyhole size={14} />
            )}
            {s.admin ? "Lock controls" : "Unlock controls"}
          </Button>
        </header>
        <section className="body">
          <div className="heading">
            <div>
              <h1>{titles[page]}</h1>
              <p>
                {
                  {
                    Overview:
                      "Real-time performance of your Apple Silicon workers.",
                    Detectors:
                      "Inspect inference models and manage launchd services.",
                    Performance:
                      "Compare latency distributions and concurrent model execution.",
                    Logs: "Review the latest messages from both worker processes.",
                    Diagnostics:
                      "Check connectivity, run inference tests and review service changes.",
                    Settings: "Manage local data collection and retention.",
                  }[page]
                }
              </p>
            </div>
            {["Overview", "Performance"].includes(page) && (
              <div className="ranges">
                {Object.entries(ranges).map(([k, v]) => (
                  <button
                    aria-pressed={range === k}
                    key={k}
                    className={range === k ? "sel" : ""}
                    onClick={() => setRange(k)}
                  >
                    {v}
                  </button>
                ))}
              </div>
            )}
          </div>
          {s.storage_error && (
            <div className="notice">
              History storage failed. Check available disk space.
            </div>
          )}
          {ids.some((k) => !s.workers[k].telemetry) && (
            <div className="notice">
              Worker timings are disabled for some services. See the staging
              guide to enable them.
            </div>
          )}
          {page === "Overview" && (
            <>
              <div className="twocol">
                {ids.map((k) => (
                  <WorkerCard
                    key={k}
                    w={s.workers[k]}
                    h={h}
                    range={range}
                    show={() => {
                      go("Detectors");
                      setTimeout(
                        () =>
                          document
                            .getElementById(k)
                            ?.scrollIntoView({ block: "nearest" }),
                        100,
                      );
                    }}
                  />
                ))}
              </div>
              <div className="mid">
                <Chart h={h} range={range} />
                <Host s={s} />
              </div>
              <Logs logs={s.logs} preview />
            </>
          )}
          {page === "Detectors" && <div className="twocol">{list}</div>}
          {page === "Performance" && (
            <>
              <Chart h={h} range={range} />
              <Performance h={h} />
            </>
          )}
          {page === "Logs" && <Logs logs={s.logs} />}
          {page === "Diagnostics" && (
            <>
              <div className="twocol">
                <article className="card">
                  <div className="row">
                    <h2 className="grow">Service checks</h2>
                    <Button
                      size="sm"
                      onClick={() => {
                        run(s.at);
                        reload((n) => n + 1);
                      }}
                    >
                      <RefreshCw size={14} />
                      Check again
                    </Button>
                  </div>
                  {ids.map((k) => (
                    <Info
                      key={k}
                      label={
                        names[k] +
                        " · " +
                        [s.workers[k].port, s.workers[k].secondary?.port]
                          .filter(Boolean)
                          .join(" / ")
                      }
                      value={
                        <Badge
                          good={s.workers[k].online}
                          text={
                            s.workers[k].online ? "Listening" : "Unavailable"
                          }
                        />
                      }
                    />
                  ))}
                  <Info
                    label="SQLite history"
                    value={s.storage_error ? "Check storage" : "Available"}
                  />
                  <Info
                    label="Last sample"
                    value={check >= s.at ? "Checking…" : time(s.at)}
                  />
                  <div className="row tools mt-5">
                    {ids.map((k) => (
                      <Button
                        key={k}
                        onClick={() => action(k, "benchmark")}
                        disabled={!s.workers[k].online}
                      >
                        <Play size={14} />
                        Test {names[k]}
                      </Button>
                    ))}
                  </div>
                </article>
                <article className="card">
                  <div className="row">
                    <h2 className="grow">Frigate</h2>
                    <Badge good={f.status === "online"} text={f.status} />
                  </div>
                  <Info label="Version" value={f.version || "—"} />
                  <Info label="Active cameras" value={f.cameras ?? "—"} />
                  <Info
                    label="Detector processes"
                    value={f.detector_count ?? "—"}
                  />
                  <Info label="Input FPS" value={fmt(f.incoming)} />
                  <Info label="Processed FPS" value={fmt(f.processed)} />
                  <Info label="Region requests/s" value={fmt(f.fps)} />
                  {f.storage_error && (
                    <Info label="Camera history" value="Write failed" />
                  )}
                  <Info label="Skipped FPS" value={fmt(f.skipped)} />
                  <Info
                    label="Mean detector latency"
                    value={fmt(f.ms) + " ms"}
                  />
                  <Info
                    label="Face processing"
                    value={f.face ? fmt(f.face) + " ms" : "No sample"}
                  />
                </article>
              </div>
              <article className="card">
                <h2>
                  Service transitions · {ranges[range as keyof typeof ranges]}
                </h2>
                {h?.events.length ? (
                  h.events.map((e, i) => (
                    <Info
                      key={i}
                      label={new Date(e.at * 1000).toLocaleString()}
                      value={
                        names[e.worker] +
                        " " +
                        e.status +
                        (e.pid ? " · PID " + e.pid : "")
                      }
                    />
                  ))
                ) : (
                  <p className="note">
                    No observed restarts or outages in this window.
                  </p>
                )}
              </article>
            </>
          )}
          {page === "Settings" && (
            <Preferences
              key={JSON.stringify(s.settings)}
              s={s}
              unlock={() => unlock(true)}
              post={(p) => post("settings", p, "Settings saved")}
            />
          )}
        </section>
      </main>
      {signIn}
      {op && (
        <Modal
          title={
            (op.action === "restart" ? "Restart " : "Benchmark ") +
            names[op.key] +
            "?"
          }
          description={
            op.action === "restart"
              ? "This briefly pauses inference on this worker. The console will wait for a new process and listening port."
              : "Send a warm-up and ten synthetic requests to this worker. This briefly shares compute with live detection and appears in timing history."
          }
          close={() => !progress && confirm(undefined)}
        >
          {error && <p className="text-red-300 mb-3">{error}</p>}
          <div className="row justify-end">
            <Button disabled={progress} onClick={() => confirm(undefined)}>
              Cancel
            </Button>
            <Button
              disabled={progress}
              variant={op.action === "restart" ? "danger" : "default"}
              onClick={() => post(op.key + "/" + op.action)}
            >
              {progress
                ? "Working…"
                : op.action === "restart"
                  ? "Restart worker"
                  : "Run benchmark"}
            </Button>
          </div>
        </Modal>
      )}
      {msg && (
        <div role="status" className="toast">
          {msg}
          <button aria-label="Dismiss" onClick={() => notify("")}>
            <X size={16} />
          </button>
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
