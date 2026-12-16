import React from "react";
import {
  LayoutDashboard,
  Database,
  Sparkles,
  Brain,
  BarChart3,
  Lightbulb,
  Bot,
  Cpu,
  FileText,
  Settings,
  ChevronRight,
} from "lucide-react";

const PRIMARY_NAV = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "cleaning", label: "Data Cleaning", icon: Sparkles },
  { id: "intelligence", label: "Intelligence", icon: Brain },
  { id: "visualizations", label: "Visualizations", icon: BarChart3 },
  { id: "insights", label: "Key Insights", icon: Lightbulb },
  { id: "analyst", label: "AI Analyst", icon: Bot },
  { id: "automl", label: "AutoML", icon: Cpu },
  { id: "reports", label: "Reports", icon: FileText },
];

const SECONDARY_NAV = [
  { id: "settings", label: "Settings", icon: Settings },
];

export default function Sidebar({
  activeTab = "overview",
  onSelectTab = () => {},
}) {
  return (
    <aside className="w-64 shrink-0 h-screen sticky top-0 flex flex-col justify-between bg-[#090d10] border-r border-white/[0.07] text-slate-300 select-none">
      {/* Top Brand Header + Primary Navigation */}
      <div className="p-4 flex flex-col gap-6 overflow-y-auto">
        {/* InsightIQ Brand Mark */}
        <div className="flex items-center gap-3 px-2 py-1.5">
          <div className="relative flex h-9 w-9 items-center justify-center rounded-lg bg-[#0f191d] border border-teal-400/30 shadow-[0_0_20px_rgba(45,212,191,0.14)]">
            <span className="h-2.5 w-2.5 rounded-full bg-teal-300" />
          </div>
          <div className="flex flex-col leading-tight">
            <span className="text-[15px] font-semibold tracking-tight text-white">
              InsightIQ
            </span>
            <span className="text-[11px] font-medium text-teal-300/75">
              Data &amp; AI Workspace
            </span>
          </div>
        </div>

        {/* Navigation Links */}
        <nav aria-label="Primary Sidebar Navigation" className="flex flex-col gap-1">
          <span className="px-3 mb-1.5 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">
            Workspace
          </span>

          {PRIMARY_NAV.map(({ id, label, icon: Icon }) => {
            const isActive = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelectTab(id)}
                className={`group flex items-center justify-between w-full px-3 py-2.5 rounded-lg text-[13.5px] font-medium transition-all duration-150 ${
                  isActive
                    ? "bg-teal-400/[0.11] text-teal-200 border border-teal-400/25 shadow-[inset_0_1px_0_rgba(94,234,212,0.12)]"
                    : "text-slate-400 hover:text-slate-100 hover:bg-white/[0.04] border border-transparent"
                }`}
              >
                <span className="flex items-center gap-3 min-w-0">
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors ${
                      isActive
                        ? "text-teal-300"
                        : "text-slate-500 group-hover:text-slate-300"
                    }`}
                  />
                  <span className="truncate">{label}</span>
                </span>
                {isActive && (
                  <ChevronRight className="h-3.5 w-3.5 text-teal-300/80 shrink-0" />
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Utility Section */}
      <div className="p-4 border-t border-white/[0.07] bg-[#070a0d]">
        {SECONDARY_NAV.map(({ id, label, icon: Icon }) => {
          const isActive = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectTab(id)}
              className={`group flex items-center gap-3 w-full px-3 py-2.5 rounded-lg text-[13.5px] font-medium transition-all duration-150 ${
                isActive
                  ? "bg-teal-400/[0.11] text-teal-200 border border-teal-400/25"
                  : "text-slate-400 hover:text-slate-100 hover:bg-white/[0.04] border border-transparent"
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 transition-colors ${
                  isActive
                    ? "text-teal-300"
                    : "text-slate-500 group-hover:text-slate-300"
                }`}
              />
              <span>{label}</span>
            </button>
          );
        })}
      </div>
    </aside>
  );
}