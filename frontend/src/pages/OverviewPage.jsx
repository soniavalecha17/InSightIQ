import React, { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import {
  Calendar,
  Upload,
  Sparkles,
  BarChart3,
  FileCheck2,
  FolderUp,
  LineChart as LineChartIcon,
  Bot,
  ArrowUpRight,
} from "lucide-react";
import MetricCard from "../components/common/MetricCard";
import {
  OVERVIEW_DATA_BY_RANGE,
  RECENT_ACTIVITY_ITEMS,
  QUICK_ACTION_ITEMS,
} from "../data/mockData";

const ACTIVITY_ICONS = {
  upload: Upload,
  cleaning: Sparkles,
  analysis: BarChart3,
  report: FileCheck2,
};

const QUICK_ICONS = {
  datasets: FolderUp,
  visualizations: LineChartIcon,
  analyst: Bot,
};

const MAX_CATEGORY_COUNT = 5;

function CustomTrendTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;

  return (
    <div className="rounded-lg border border-white/[0.1] bg-[#0b1015] px-3 py-2 shadow-xl text-xs">
      <p className="font-semibold text-white mb-1">{label}</p>
      {payload.map((entry) => (
        <div
          key={entry.dataKey}
          className="flex items-center justify-between gap-4 py-0.5"
        >
          <span className="flex items-center gap-1.5 text-slate-300">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: entry.color }}
            />
            {entry.name}
          </span>
          <span className="font-medium text-white">{entry.value}</span>
        </div>
      ))}
    </div>
  );
}

export default function OverviewPage({
  onNavigate = () => {},
  searchQuery = "",
}) {
  const [dateRange, setDateRange] = useState("30d");

  const currentRangeData =
    OVERVIEW_DATA_BY_RANGE[dateRange] || OVERVIEW_DATA_BY_RANGE["30d"];

  const normalizedSearch = searchQuery.trim().toLowerCase();

  const filteredKpis = useMemo(() => {
    if (!normalizedSearch) return currentRangeData.kpis;
    const matches = currentRangeData.kpis.filter(
      (item) =>
        item.label.toLowerCase().includes(normalizedSearch) ||
        item.subtext.toLowerCase().includes(normalizedSearch)
    );
    return matches.length > 0 ? matches : currentRangeData.kpis;
  }, [currentRangeData.kpis, normalizedSearch]);

  const filteredActivity = useMemo(() => {
    if (!normalizedSearch) return RECENT_ACTIVITY_ITEMS;
    return RECENT_ACTIVITY_ITEMS.filter(
      (item) =>
        item.title.toLowerCase().includes(normalizedSearch) ||
        item.meta.toLowerCase().includes(normalizedSearch)
    );
  }, [normalizedSearch]);

  const filteredCategories = useMemo(() => {
    if (!normalizedSearch) return currentRangeData.categoryDistribution;
    return currentRangeData.categoryDistribution.filter((item) =>
      item.category.toLowerCase().includes(normalizedSearch)
    );
  }, [currentRangeData.categoryDistribution, normalizedSearch]);

  return (
    <div className="max-w-7xl mx-auto flex flex-col gap-6">
      {/* 1. Page Header + Active Session + Date Range Filter */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-2">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-2xl font-semibold tracking-tight text-white">
              Workspace Overview
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-400/25 bg-teal-400/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-teal-200">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-300" />
              Active session
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Your data, insights and analytical activity at a glance.
          </p>
        </div>

        {/* Date Range Selector */}
        <div className="flex items-center gap-2 self-start sm:self-center rounded-lg border border-white/[0.09] bg-[#0c1116] px-3 py-1.5 text-xs text-slate-200">
          <Calendar className="h-3.5 w-3.5 text-teal-300 shrink-0" />
          <label htmlFor="overview-date-range" className="sr-only">
            Select date range
          </label>
          <select
            id="overview-date-range"
            value={dateRange}
            onChange={(e) => setDateRange(e.target.value)}
            className="bg-transparent text-xs font-medium text-slate-100 focus:outline-none cursor-pointer pr-1"
          >
            <option value="7d" className="bg-[#0c1116] text-slate-100">
              Last 7 days
            </option>
            <option value="30d" className="bg-[#0c1116] text-slate-100">
              Last 30 days
            </option>
            <option value="90d" className="bg-[#0c1116] text-slate-100">
              Last 90 days
            </option>
          </select>
        </div>
      </div>

      {/* 2. KPI Row (4 Cards) */}
      <section
        aria-label="Key Performance Indicators"
        className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
      >
        {filteredKpis.map((kpi) => (
          <MetricCard
            key={kpi.id}
            label={kpi.label}
            value={kpi.value}
            subtext={kpi.subtext}
            trend={kpi.trend}
            positive={kpi.positive}
            sparkline={kpi.sparkline}
          />
        ))}
      </section>

      {/* 3. Analytics Section: Trend Line Chart + Category Distribution */}
      <section
        aria-label="Analytics Charts"
        className="grid grid-cols-1 lg:grid-cols-12 gap-5"
      >
        {/* Main Trend Line Chart (7 cols) */}
        <div className="lg:col-span-7 rounded-xl border border-white/[0.08] bg-[#0c1116] p-5 shadow-[0_8px_24px_rgba(0,0,0,0.28)] flex flex-col justify-between gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Dataset activity over time
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Uploads and completed analyses ({currentRangeData.label})
              </p>
            </div>

            <div className="flex items-center gap-4 text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-teal-300" />
                Uploads
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-sky-400" />
                Analyses
              </span>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={currentRangeData.activitySeries}
                margin={{ top: 10, right: 12, left: -18, bottom: 0 }}
              >
                <CartesianGrid
                  stroke="rgba(255,255,255,0.05)"
                  strokeDasharray="3 3"
                  vertical={false}
                />
                <XAxis
                  dataKey="period"
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  axisLine={{ stroke: "rgba(255,255,255,0.08)" }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: "#94a3b8", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<CustomTrendTooltip />} />
                <Line
                  type="monotone"
                  dataKey="uploads"
                  name="Uploads"
                  stroke="#5eead4"
                  strokeWidth={2.2}
                  dot={{ r: 3, fill: "#5eead4", strokeWidth: 0 }}
                  activeDot={{ r: 5, fill: "#5eead4" }}
                />
                <Line
                  type="monotone"
                  dataKey="analyses"
                  name="Analyses"
                  stroke="#38bdf8"
                  strokeWidth={2.2}
                  dot={{ r: 3, fill: "#38bdf8", strokeWidth: 0 }}
                  activeDot={{ r: 5, fill: "#38bdf8" }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Secondary Category Distribution Chart (5 cols) */}
        <div className="lg:col-span-5 rounded-xl border border-white/[0.08] bg-[#0c1116] p-5 shadow-[0_8px_24px_rgba(0,0,0,0.28)] flex flex-col justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Category distribution
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Datasets grouped by detected domain
            </p>
          </div>

          <div className="flex flex-col gap-3.5 my-auto">
            {filteredCategories.length > 0 ? (
              filteredCategories.map((item) => {
                const widthPct = Math.min(
                  100,
                  Math.round((item.count / MAX_CATEGORY_COUNT) * 100)
                );
                return (
                  <div key={item.category} className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200">
                        {item.category}
                      </span>
                      <span className="text-slate-400">
                        <strong className="text-white font-semibold">
                          {item.count}
                        </strong>{" "}
                        · {item.share}
                      </span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-white/[0.06] overflow-hidden">
                      <div
                        className="h-full rounded-full bg-teal-400/80 transition-all duration-300"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })
            ) : (
              <p className="text-xs text-slate-500 py-8 text-center">
                No matching categories for &ldquo;{searchQuery}&rdquo;.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* 4. Bottom Row: Compact Recent Activity + Quick Actions */}
      <section
        aria-label="Recent Activity and Quick Actions"
        className="grid grid-cols-1 lg:grid-cols-12 gap-5"
      >
        {/* Compact Recent Activity (5 cols) */}
        <div className="lg:col-span-5 rounded-xl border border-white/[0.08] bg-[#0c1116] p-5 shadow-[0_8px_24px_rgba(0,0,0,0.28)] flex flex-col justify-between">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-white">Recent activity</h2>
            <span className="text-[11px] text-slate-500">Latest events</span>
          </div>

          <ul className="flex flex-col divide-y divide-white/[0.06]">
            {filteredActivity.length > 0 ? (
              filteredActivity.map((item) => {
                const Icon = ACTIVITY_ICONS[item.type] || FileCheck2;
                return (
                  <li
                    key={item.id}
                    className="py-2.5 first:pt-0 last:pb-0 flex items-center justify-between gap-3"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-teal-400/20 bg-teal-400/[0.07] text-teal-300">
                        <Icon className="h-3.5 w-3.5" />
                      </span>
                      <div className="min-w-0">
                        <p className="text-xs font-medium text-slate-100 truncate">
                          {item.title}
                        </p>
                        <p className="text-[11px] text-slate-400 truncate">
                          {item.meta}
                        </p>
                      </div>
                    </div>
                    <span className="text-[11px] text-slate-500 shrink-0">
                      {item.timestamp}
                    </span>
                  </li>
                );
              })
            ) : (
              <li className="py-6 text-center text-xs text-slate-500">
                No matching activity items.
              </li>
            )}
          </ul>
        </div>

        {/* Quick Actions (7 cols) */}
        <div className="lg:col-span-7 rounded-xl border border-white/[0.08] bg-[#0c1116] p-5 shadow-[0_8px_24px_rgba(0,0,0,0.28)] flex flex-col justify-between gap-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white">Quick actions</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Jump directly into core workflows
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 my-auto">
            {QUICK_ACTION_ITEMS.map((action) => {
              const Icon = QUICK_ICONS[action.id] || FolderUp;
              return (
                <button
                  key={action.id}
                  type="button"
                  onClick={() => onNavigate(action.id)}
                  className="group text-left rounded-xl border border-white/[0.07] bg-[#090d11] hover:bg-[#0f171e] hover:border-teal-400/35 hover:-translate-y-0.5 p-4 transition-all duration-150 flex flex-col justify-between gap-3"
                >
                  <div className="flex items-center justify-between">
                    <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-teal-400/20 bg-teal-400/[0.08] text-teal-300 group-hover:border-teal-400/40 transition-colors">
                      <Icon className="h-4 w-4" />
                    </span>
                    <ArrowUpRight className="h-4 w-4 text-slate-500 group-hover:text-teal-300 transition-colors" />
                  </div>

                  <div>
                    <p className="text-xs font-semibold text-white">
                      {action.title}
                    </p>
                    <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">
                      {action.description}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}