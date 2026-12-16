import React from "react";
import { ResponsiveContainer, LineChart, Line } from "recharts";
import { TrendingUp, TrendingDown } from "lucide-react";

export default function MetricCard({
  label,
  value,
  subtext,
  trend,
  positive = true,
  sparkline = [],
}) {
  const chartData = sparkline.map((val, idx) => ({ idx, val }));

  return (
    <div className="group rounded-xl border border-white/[0.08] bg-[#0c1116] hover:bg-[#0f161d] hover:border-teal-400/30 p-5 transition-all duration-150 flex flex-col justify-between gap-4 shadow-[0_8px_24px_rgba(0,0,0,0.28)]">
      {/* Top Row: Label + Trend Badge */}
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-medium text-slate-400">{label}</p>
          {subtext && (
            <p className="text-[11px] text-slate-500 mt-0.5">{subtext}</p>
          )}
        </div>

        {trend && (
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium shrink-0 border ${
              positive
                ? "border-teal-400/25 bg-teal-400/[0.08] text-teal-300"
                : "border-rose-400/25 bg-rose-400/[0.08] text-rose-300"
            }`}
          >
            {positive ? (
              <TrendingUp className="h-3 w-3" />
            ) : (
              <TrendingDown className="h-3 w-3" />
            )}
            <span>{trend}</span>
          </span>
        )}
      </div>

      {/* Bottom Row: Large Metric + Mini Sparkline */}
      <div className="flex items-end justify-between gap-3 pt-1">
        <span className="text-2xl sm:text-[26px] font-semibold tracking-tight text-white leading-none">
          {value}
        </span>

        {chartData.length > 1 && (
          <div className="h-9 w-24 shrink-0">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <Line
                  type="monotone"
                  dataKey="val"
                  stroke="#5eead4"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
}