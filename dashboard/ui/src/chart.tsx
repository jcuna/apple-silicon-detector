import { useEffect, useRef } from "react";
import * as ec from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
ec.use([LineChart, GridComponent, TooltipComponent, CanvasRenderer]);
export const ids = ["yolo", "arcface"] as const;
export type Key = (typeof ids)[number];
export const names = { yolo: "YOLO", arcface: "ArcFace" };
export const colors = { yolo: "#a28aff", arcface: "#36d7cd" };
export type Metric = "ms" | "rate" | "cpu" | "mem";
export type Point = { at: number } & Record<Key, Record<Metric, number | null>>;
export function Plot({
  data,
  metric,
  only,
  range,
}: {
  data: Point[];
  metric: Metric;
  only?: Key;
  range: string;
}) {
  const el = useRef<HTMLDivElement>(null);
  const valid = data.some((d) =>
    (only ? [only] : ids).some((k) => d[k][metric] != null),
  );
  useEffect(() => {
    if (!el.current || !valid) return;
    const chart = ec.init(el.current, undefined, { renderer: "canvas" });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(el.current);
    const unit = { ms: "ms", cpu: "%", mem: "MB", rate: "req/s" }[metric];
    const label = (v: number) =>
      new Date(v).toLocaleString(
        [],
        range === "7d"
          ? { month: "short", day: "numeric", hour: "2-digit" }
          : {
              hour: "2-digit",
              minute: "2-digit",
              second: range === "live" ? "2-digit" : undefined,
              hour12: false,
            },
      );
    const series = (only ? [only] : ids).map((k) => ({
      name: names[k],
      type: "line",
      smooth: 0.22,
      connectNulls: false,
      showSymbol: true,
      symbol: "circle",
      symbolSize: (_: unknown, p: { dataIndex: number }) => {
        let i = p.dataIndex;
        return (data[i - 1]?.[k][metric] == null &&
          data[i + 1]?.[k][metric] == null) ||
          i === data.length - 1
          ? only
            ? 4
            : 6
          : 0;
      },
      data: data.map((d) => [d.at * 1000, d[k][metric]]),
      itemStyle: { color: colors[k] },
      lineStyle: { width: only ? 1.8 : 2.2 },
      areaStyle: {
        color: new ec.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: colors[k] + (only ? "65" : "42") },
          { offset: 1, color: colors[k] + "01" },
        ]),
      },
    }));
    chart.setOption({
      animation: false,
      grid: only
        ? { top: 5, right: 4, left: 4, bottom: 3 }
        : { top: 15, left: 5, bottom: 5, right: 15, containLabel: true },
      tooltip: only
        ? { show: false }
        : {
            trigger: "axis",
            confine: true,
            backgroundColor: "#1b1e29",
            borderColor: "#333846",
            textStyle: { color: "#f4f5fa", fontSize: 12 },
            valueFormatter: (v: number) =>
              v == null ? "Idle" : v + " " + unit,
          },
      xAxis: {
        type: "time",
        show: !only,
        axisTick: { show: false },
        axisLine: { show: false },
        splitNumber: 5,
        axisLabel: {
          formatter: label,
          color: "#9299ac",
          fontSize: 11,
          hideOverlap: true,
          margin: 14,
        },
      },
      yAxis: {
        type: "value",
        show: !only,
        min: 0,
        splitNumber: 4,
        axisLabel: {
          color: "#9299ac",
          fontSize: 11,
          formatter: "{value}" + (unit === "%" ? "%" : ""),
        },
        splitLine: { lineStyle: { color: "#2b2d39", type: "dashed" } },
      },
      series,
    });
    return () => {
      observer.disconnect();
      chart.dispose();
    };
  }, [data, metric, only, range, valid]);
  return (
    <div
      className={only ? "mini" : "plot"}
      key={valid ? "chart" : "empty"}
      ref={el}
      role="img"
      aria-label={
        metric + " trend for " + (only ? names[only] : "both detectors")
      }
    >
      {!valid && (
        <span>
          {only
            ? "Awaiting requests"
            : "Waiting for samples in this time range"}
        </span>
      )}
    </div>
  );
}
