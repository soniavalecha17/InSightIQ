import React, { useState, useRef, useEffect } from "react";
import {
  Search,
  Bell,
  Database,
  ChevronDown,
  User,
  Settings,
  LogOut,
} from "lucide-react";

export default function Navbar({
  workspaceName = "InsightIQ Workspace",
  activeDataset = "",
  datasetStatus = "",
  searchQuery = "",
  onSearchChange = () => {},
  onOpenSettings = () => {},
  onOpenProfile = () => {},
  onLogout = () => {},
  userName = "Sonia",
  userEmail = "sonia@insightiq.app",
}) {
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);

  const notifRef = useRef(null);
  const profileRef = useRef(null);

  useEffect(() => {
    function handleOutsideClick(event) {
      if (notifRef.current && !notifRef.current.contains(event.target)) {
        setNotificationsOpen(false);
      }
      if (profileRef.current && !profileRef.current.contains(event.target)) {
        setProfileMenuOpen(false);
      }
    }

    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  const hasDataset = Boolean(activeDataset && activeDataset.trim());

  return (
    <header className="h-16 shrink-0 sticky top-0 z-20 flex items-center justify-between gap-4 px-4 sm:px-6 bg-[#090d10]/95 backdrop-blur border-b border-white/[0.07] text-slate-200">
      {/* Left: Workspace Name + Current Dataset Indicator */}
      <div className="flex items-center gap-3 min-w-0">
        <span className="text-sm font-semibold tracking-tight text-white truncate">
          {workspaceName}
        </span>

        <span
          className={`hidden sm:inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium border transition-colors ${
            hasDataset
              ? "border-teal-400/30 bg-teal-400/[0.09] text-teal-200"
              : "border-white/[0.08] bg-[#0d1318] text-slate-400"
          }`}
        >
          <Database
            className={`h-3.5 w-3.5 shrink-0 ${
              hasDataset ? "text-teal-300" : "text-slate-500"
            }`}
          />
          <span className="truncate max-w-[180px]">
            {hasDataset ? activeDataset : "No dataset selected"}
          </span>
          {hasDataset && datasetStatus && (
            <>
              <span className="h-1.5 w-1.5 rounded-full bg-teal-300" />
              <span className="text-[11px] text-teal-300/90">
                {datasetStatus}
              </span>
            </>
          )}
        </span>
      </div>

      {/* Right: Search + Notifications + User Profile Dropdown */}
      <div className="flex items-center gap-2.5 sm:gap-3">
        {/* Search Input */}
        <label className="relative flex items-center w-40 sm:w-56 md:w-64">
          <Search className="h-4 w-4 text-slate-500 absolute left-3 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search..."
            aria-label="Search workspace"
            className="w-full pl-9 pr-3 py-1.5 rounded-lg bg-[#0d1318] border border-white/[0.08] text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-teal-400/40 transition-colors duration-150"
          />
        </label>

        {/* Notification Bell & Popover */}
        <div className="relative" ref={notifRef}>
          <button
            type="button"
            onClick={() => {
              setNotificationsOpen((prev) => !prev);
              setProfileMenuOpen(false);
            }}
            aria-label="Notifications"
            className="relative flex h-9 w-9 items-center justify-center rounded-lg bg-[#0d1318] border border-white/[0.08] text-slate-400 hover:text-teal-200 hover:border-teal-400/30 hover:bg-teal-400/[0.06] transition-all duration-150"
          >
            <Bell className="h-4 w-4" />
            <span className="h-1.5 w-1.5 rounded-full bg-teal-300 absolute top-2 right-2" />
          </button>

          {notificationsOpen && (
            <div className="absolute right-0 mt-2 w-72 rounded-xl border border-white/[0.09] bg-[#0c1115] p-3.5 shadow-2xl text-xs z-30">
              <div className="flex items-center justify-between pb-2 mb-2 border-b border-white/[0.07]">
                <span className="font-semibold text-white">Notifications</span>
                <span className="text-[11px] text-teal-300">1 new</span>
              </div>
              <p className="text-slate-400 leading-relaxed">
                {hasDataset
                  ? `Active dataset "${activeDataset}" is ready for analysis.`
                  : "No dataset selected yet. Head to Datasets to upload or pick a sample file."}
              </p>
            </div>
          )}
        </div>

        {/* User Avatar & Profile / Settings Dropdown */}
        <div className="relative" ref={profileRef}>
          <button
            type="button"
            onClick={() => {
              setProfileMenuOpen((prev) => !prev);
              setNotificationsOpen(false);
            }}
            aria-expanded={profileMenuOpen}
            aria-label="User profile menu"
            className="flex items-center gap-2 pl-1.5 pr-2.5 py-1 rounded-lg bg-[#0d1318] border border-white/[0.08] hover:border-teal-400/30 hover:bg-white/[0.03] transition-all duration-150"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-teal-400/15 border border-teal-400/30 text-teal-200 text-xs font-semibold">
              {userName.charAt(0).toUpperCase()}
            </span>
            <span className="hidden md:block text-xs font-medium text-slate-200">
              {userName}
            </span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-slate-500 transition-transform duration-150 ${
                profileMenuOpen ? "rotate-180 text-teal-300" : ""
              }`}
            />
          </button>

          {profileMenuOpen && (
            <div className="absolute right-0 mt-2 w-56 rounded-xl border border-white/[0.09] bg-[#0c1115] py-1.5 shadow-2xl text-xs z-30">
              <div className="px-3.5 py-2 border-b border-white/[0.07]">
                <p className="font-semibold text-white truncate">{userName}</p>
                <p className="text-[11px] text-slate-400 truncate">
                  {userEmail}
                </p>
              </div>

              <button
                type="button"
                onClick={() => {
                  setProfileMenuOpen(false);
                  onOpenProfile();
                }}
                className="flex items-center gap-2.5 w-full px-3.5 py-2 text-left text-slate-300 hover:text-white hover:bg-white/[0.04] transition-colors"
              >
                <User className="h-3.5 w-3.5 text-slate-400" />
                <span>Profile</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setProfileMenuOpen(false);
                  onOpenSettings();
                }}
                className="flex items-center gap-2.5 w-full px-3.5 py-2 text-left text-slate-300 hover:text-white hover:bg-white/[0.04] transition-colors"
              >
                <Settings className="h-3.5 w-3.5 text-slate-400" />
                <span>Settings</span>
              </button>

              <div className="my-1 border-t border-white/[0.07]" />

              <button
                type="button"
                onClick={() => {
                  setProfileMenuOpen(false);
                  onLogout();
                }}
                className="flex items-center gap-2.5 w-full px-3.5 py-2 text-left text-rose-300 hover:text-rose-200 hover:bg-rose-500/[0.08] transition-colors"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span>Sign out</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}