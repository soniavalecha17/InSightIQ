import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import Sidebar from "../components/layout/SideBar";
import Navbar from "../components/layout/Navbar";
import OverviewPage from "./OverviewPage";
import DatasetsPage from "./DatasetsPage";

const SECTION_TITLES = {
  overview: "Workspace Overview",
  datasets: "Your Data Library",
  cleaning: "Data Cleaning",
  intelligence: "Dataset Intelligence",
  visualizations: "Visualizations",
  insights: "Key Insights",
  analyst: "AI Data Analyst",
  automl: "AutoML Engine",
  reports: "Reports",
  settings: "Workspace Settings",
};

function WorkspacePage() {
  const navigate = useNavigate();
  const [activeTab, setActiveTab] = useState("overview");
  const [activeDataset, setActiveDataset] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  function handleSelectDataset(datasetName) {
    setActiveDataset(datasetName);
  }

  return (
    <div className="min-h-screen flex bg-[#06090b] text-slate-100 selection:bg-teal-400/20 selection:text-teal-200">
      {/* Left Navigation Rail */}
      <Sidebar activeTab={activeTab} onSelectTab={setActiveTab} />

      {/* Right Content Column */}
      <div className="flex-1 min-w-0 flex flex-col relative overflow-x-hidden">
        {/* Subtle top ambient glow */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-24 left-1/3 h-64 w-[36rem] rounded-full bg-teal-400/[0.05] blur-3xl"
        />

        <Navbar
          workspaceName="InsightIQ Workspace"
          activeDataset={activeDataset}
          datasetStatus={activeDataset ? "Ready" : ""}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onOpenProfile={() => navigate("/profile")}
          onOpenSettings={() => setActiveTab("settings")}
          onLogout={() => navigate("/")}
        />

        <main className="relative z-10 flex-1 px-5 py-6 md:px-8 md:py-7">
          {activeTab === "overview" && (
            <OverviewPage
              onNavigate={(targetTab) => setActiveTab(targetTab)}
              searchQuery={searchQuery}
            />
          )}

          {activeTab === "datasets" && (
            <DatasetsPage
              activeDataset={activeDataset}
              onSelectDataset={handleSelectDataset}
              onNavigate={(targetTab) => setActiveTab(targetTab)}
              searchQuery={searchQuery}
            />
          )}

          {activeTab !== "overview" && activeTab !== "datasets" && (
            <div className="iq-page-stack">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                <div>
                  <h1 className="text-2xl font-semibold tracking-tight text-white">
                    {SECTION_TITLES[activeTab] || "Workspace"}
                  </h1>
                  <p className="text-sm text-slate-400 mt-1">
                    {activeDataset
                      ? `Active dataset: ${activeDataset}`
                      : "No dataset selected yet. Choose or upload one in Datasets."}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => setActiveTab("datasets")}
                  className="self-start sm:self-center rounded-xl border border-teal-400/30 bg-teal-400/[0.1] hover:bg-teal-400/[0.16] px-4 py-2 text-xs font-medium text-teal-200 transition-colors cursor-pointer"
                >
                  Manage Datasets
                </button>
              </div>

              <div className="iq-card">
                <h2 className="text-base font-semibold text-white">
                  {SECTION_TITLES[activeTab] || "Workspace"} Module
                </h2>
                <p className="text-sm text-slate-400 mt-1.5 leading-relaxed">
                  {activeDataset ? (
                    <>
                      Connected to{" "}
                      <span className="font-mono text-teal-300">
                        {activeDataset}
                      </span>
                      . Ready to connect this view to its corresponding FastAPI
                      endpoint.
                    </>
                  ) : (
                    <>
                      Select a dataset from{" "}
                      <button
                        type="button"
                        onClick={() => setActiveTab("datasets")}
                        className="text-teal-300 underline underline-offset-2 hover:text-teal-200 cursor-pointer"
                      >
                        Your Data Library
                      </button>{" "}
                      to begin analyzing.
                    </>
                  )}
                </p>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default WorkspacePage;