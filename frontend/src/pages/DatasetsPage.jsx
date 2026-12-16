import React, { useState, useMemo, useRef } from "react";
import {
  UploadCloud,
  FileSpreadsheet,
  FileJson,
  CheckCircle2,
  AlertCircle,
  Eye,
  Download,
  Trash2,
  Sparkles,
  Brain,
  BarChart3,
  Search,
  Database,
  X,
} from "lucide-react";
import { WORKSPACE_DATASETS } from "../data/mockData";

const MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024; // 50 MB

const STATUS_BADGE_STYLES = {
  Analyzed: "border-teal-400/30 bg-teal-400/[0.1] text-teal-200",
  Uploaded: "border-sky-400/30 bg-sky-400/[0.1] text-sky-200",
  Failed: "border-rose-400/30 bg-rose-400/[0.1] text-rose-200",
};

function parseQuickPreview(fileName, textContent) {
  const ext = fileName.split(".").pop()?.toUpperCase() || "CSV";
  try {
    if (ext === "JSON") {
      const parsed = JSON.parse(textContent);
      const rowsArr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.data)
        ? parsed.data
        : [];
      if (rowsArr.length > 0 && typeof rowsArr[0] === "object") {
        const keys = Object.keys(rowsArr[0]);
        return {
          rows: rowsArr.length,
          columns: keys.length,
          schema: keys.map((k) => ({
            name: k,
            dtype: typeof rowsArr[0][k] === "number" ? "number" : "string",
          })),
          previewRows: rowsArr.slice(0, 15),
        };
      }
    } else {
      const lines = textContent
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean);
      if (lines.length > 1) {
        const headers = lines[0].split(",").map((h) => h.trim());
        const previewRows = lines.slice(1, 16).map((line) => {
          const cells = line.split(",").map((c) => c.trim());
          const obj = {};
          headers.forEach((h, idx) => {
            obj[h || `col_${idx + 1}`] = cells[idx] ?? "";
          });
          return obj;
        });
        return {
          rows: Math.max(lines.length - 1, 0),
          columns: headers.length,
          schema: headers.map((h) => ({
            name: h || "column",
            dtype: "string",
          })),
          previewRows,
        };
      }
    }
  } catch {
    // Fall back to metadata-only preview when local parse isn't tabular
  }
  return {
    rows: 120,
    columns: 5,
    schema: [
      { name: "id", dtype: "int64" },
      { name: "label", dtype: "string" },
      { name: "value", dtype: "float64" },
    ],
    previewRows: [],
  };
}

export default function DatasetsPage({
  activeDataset = "",
  onSelectDataset = () => {},
  onNavigate = () => {},
  searchQuery = "",
}) {
  const [datasets, setDatasets] = useState(WORKSPACE_DATASETS);
  const [inspectedId, setInspectedId] = useState(WORKSPACE_DATASETS[0]?.id || "");
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);

  // Filters
  const [librarySearch, setLibrarySearch] = useState("");
  const [typeFilter, setTypeFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");

  // Upload states: idle | uploading | success | error
  const [uploadState, setUploadState] = useState("idle");
  const [uploadMessage, setUploadMessage] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const fileInputRef = useRef(null);

  const combinedSearch = (librarySearch || searchQuery).trim().toLowerCase();

  const inspectedDataset = useMemo(
    () => datasets.find((d) => d.id === inspectedId) || null,
    [datasets, inspectedId]
  );

  const filteredDatasets = useMemo(() => {
    return datasets.filter((item) => {
      const matchesType = typeFilter === "ALL" || item.type === typeFilter;
      const matchesStatus =
        statusFilter === "ALL" || item.status === statusFilter;
      const matchesQuery =
        !combinedSearch ||
        item.name.toLowerCase().includes(combinedSearch) ||
        item.type.toLowerCase().includes(combinedSearch) ||
        item.status.toLowerCase().includes(combinedSearch);
      return matchesType && matchesStatus && matchesQuery;
    });
  }, [datasets, typeFilter, statusFilter, combinedSearch]);

  const summaryStats = useMemo(() => {
    const totalDatasets = datasets.length;
    const totalRows = datasets.reduce((acc, d) => acc + (Number(d.rows) || 0), 0);
    const totalMb = datasets.reduce((acc, d) => acc + (Number(d.sizeMb) || 0), 0);
    return {
      totalDatasets,
      totalRecordsLabel:
        totalRows >= 1000 ? `${(totalRows / 1000).toFixed(1)}K` : String(totalRows),
      storageLabel: `${totalMb.toFixed(1)} MB`,
    };
  }, [datasets]);

  async function processUploadedFile(file) {
    if (!file) return;

    const ext = file.name.split(".").pop()?.toUpperCase();
    if (ext !== "CSV" && ext !== "JSON") {
      setUploadState("error");
      setUploadMessage("Unsupported file type. Please upload a CSV or JSON file.");
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setUploadState("error");
      setUploadMessage("File exceeds the 50 MB maximum size limit.");
      return;
    }

    setUploadState("uploading");
    setUploadMessage(`Uploading ${file.name}...`);

    const text = await file.text().catch(() => "");
    const parsed = parseQuickPreview(file.name, text);
    const sizeMb = Number((file.size / (1024 * 1024)).toFixed(2)) || 0.1;

    const created = {
      id: `ds-${Date.now()}`,
      name: file.name,
      type: ext,
      rows: parsed.rows,
      rowsLabel: parsed.rows.toLocaleString(),
      columns: parsed.columns,
      sizeMb,
      sizeLabel: `${sizeMb} MB`,
      uploadedAt: "Just now",
      status: "Uploaded",
      missingValues: 0,
      duplicateRecords: 0,
      schema: parsed.schema,
      previewRows: parsed.previewRows,
    };

    setDatasets((prev) => [created, ...prev]);
    setInspectedId(created.id);
    onSelectDataset(created.name);
    setUploadState("success");
    setUploadMessage(`${file.name} uploaded and set as active dataset.`);
  }

  function handleFileInputChange(e) {
    const file = e.target.files?.[0];
    if (file) processUploadedFile(file);
    e.target.value = "";
  }

  function handleDrop(e) {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processUploadedFile(file);
  }

  function handleDownloadDataset(dataset) {
    const isJson = dataset.type === "JSON";
    const content = isJson
      ? JSON.stringify(dataset.previewRows, null, 2)
      : dataset.previewRows.length > 0
      ? [
          Object.keys(dataset.previewRows[0]).join(","),
          ...dataset.previewRows.map((row) =>
            Object.values(row)
              .map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`)
              .join(",")
          ),
        ].join("\n")
      : `dataset_name,rows,columns\n${dataset.name},${dataset.rows},${dataset.columns}`;

    const blob = new Blob([content], {
      type: isJson ? "application/json" : "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = dataset.name;
    link.click();
    URL.revokeObjectURL(url);
  }

  function handleConfirmDelete(id) {
    const target = datasets.find((d) => d.id === id);
    const remaining = datasets.filter((d) => d.id !== id);
    setDatasets(remaining);
    setConfirmDeleteId(null);

    if (inspectedId === id) {
      setInspectedId(remaining[0]?.id || "");
    }
    if (target && activeDataset === target.name) {
      onSelectDataset(remaining[0]?.name || "");
    }
  }

  return (
    <div className="iq-page-stack">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Your Data Library
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload, organize and manage all your datasets in one place.
          </p>
        </div>

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-2 self-start sm:self-center rounded-xl border border-teal-400/35 bg-teal-400/[0.12] hover:bg-teal-400/[0.18] px-4 py-2.5 text-xs font-semibold text-teal-200 transition-colors cursor-pointer"
        >
          <UploadCloud className="h-4 w-4 text-teal-300" />
          <span>Browse Files</span>
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.json,text/csv,application/json"
          onChange={handleFileInputChange}
          className="hidden"
        />
      </div>

      {/* Upload Status Feedback Banner (Uploading / Success / Error) */}
      {uploadState !== "idle" && uploadMessage && (
        <div
          role="status"
          className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-3 text-xs ${
            uploadState === "error"
              ? "border-rose-400/35 bg-rose-500/[0.08] text-rose-200"
              : uploadState === "success"
              ? "border-teal-400/35 bg-teal-400/[0.08] text-teal-200"
              : "border-white/[0.1] bg-[#0c1116] text-slate-300"
          }`}
        >
          <span className="flex items-center gap-2">
            {uploadState === "error" ? (
              <AlertCircle className="h-4 w-4 text-rose-300 shrink-0" />
            ) : (
              <CheckCircle2 className="h-4 w-4 text-teal-300 shrink-0" />
            )}
            <span>{uploadMessage}</span>
          </span>
          <button
            type="button"
            onClick={() => {
              setUploadState("idle");
              setUploadMessage("");
            }}
            aria-label="Dismiss upload message"
            className="text-slate-400 hover:text-white transition-colors"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Drag & Drop Upload Zone */}
      <div
        onClick={() => fileInputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        className={`iq-card cursor-pointer border-dashed flex flex-col sm:flex-row items-center justify-between gap-4 ${
          isDragging
            ? "border-teal-400 bg-teal-400/[0.06]"
            : "border-white/[0.14] hover:border-teal-400/40"
        }`}
      >
        <div className="flex items-center gap-4">
          <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-teal-400/25 bg-teal-400/[0.09] text-teal-300">
            <UploadCloud className="h-5 w-5" />
          </span>
          <div>
            <p className="text-sm font-semibold text-white">
              Drag and drop CSV or JSON files here
            </p>
            <p className="text-xs text-slate-400 mt-1">
              or browse files · Max 50 MB per dataset
            </p>
          </div>
        </div>

        <span className="rounded-lg border border-white/[0.09] bg-[#090d11] px-3.5 py-2 text-xs font-medium text-slate-200 shrink-0">
          Select CSV / JSON
        </span>
      </div>

      {/* Three Summary Cards */}
      <section
        aria-label="Library Summary Metrics"
        className="grid grid-cols-1 sm:grid-cols-3 gap-5"
      >
        <div className="iq-card">
          <p className="text-xs font-medium text-slate-400">Total datasets</p>
          <p className="text-2xl font-semibold text-white mt-2">
            {summaryStats.totalDatasets}
          </p>
          <p className="text-[11px] text-slate-500 mt-1">
            Stored in workspace library
          </p>
        </div>

        <div className="iq-card">
          <p className="text-xs font-medium text-slate-400">Total records</p>
          <p className="text-2xl font-semibold text-white mt-2">
            {summaryStats.totalRecordsLabel}
          </p>
          <p className="text-[11px] text-slate-500 mt-1">
            Across all uploaded datasets
          </p>
        </div>

        <div className="iq-card">
          <p className="text-xs font-medium text-slate-400">Storage used</p>
          <p className="text-2xl font-semibold text-teal-300 mt-2">
            {summaryStats.storageLabel}
          </p>
          <p className="text-[11px] text-slate-500 mt-1">
            Of 50 MB per-file upload limit
          </p>
        </div>
      </section>

      {/* Dataset Library Section (Search + Filters + Table) */}
      <section className="iq-card flex flex-col gap-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-white">Your Datasets</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Click a dataset to inspect its preview, schema, and data quality
            </p>
          </div>

          {/* Search + Type Filter + Status Filter */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="iq-search-wrapper">
              <Search className="iq-search-icon" />
              <input
                type="text"
                value={librarySearch}
                onChange={(e) => setLibrarySearch(e.target.value)}
                placeholder="Search by filename..."
                aria-label="Search datasets by filename"
                className="iq-search-input"
              />
            </div>

            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              aria-label="Filter by file type"
              className="rounded-[10px] border border-white/[0.08] bg-[#0d1318] px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-teal-400/40"
            >
              <option value="ALL">All types</option>
              <option value="CSV">CSV</option>
              <option value="JSON">JSON</option>
            </select>

            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              className="rounded-[10px] border border-white/[0.08] bg-[#0d1318] px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-teal-400/40"
            >
              <option value="ALL">All datasets</option>
              <option value="Uploaded">Uploaded</option>
              <option value="Analyzed">Analyzed</option>
              <option value="Failed">Failed</option>
            </select>
          </div>
        </div>

        {/* Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-slate-500">
                <th className="py-3 pr-4 font-medium">Dataset</th>
                <th className="py-3 px-3 font-medium">Type</th>
                <th className="py-3 px-3 font-medium">Rows</th>
                <th className="py-3 px-3 font-medium">Columns</th>
                <th className="py-3 px-3 font-medium">Size</th>
                <th className="py-3 px-3 font-medium">Uploaded</th>
                <th className="py-3 px-3 font-medium">Status</th>
                <th className="py-3 pl-3 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {filteredDatasets.length > 0 ? (
                filteredDatasets.map((item) => {
                  const isInspected = inspectedDataset?.id === item.id;
                  const isActive = activeDataset === item.name;
                  const FileIcon =
                    item.type === "JSON" ? FileJson : FileSpreadsheet;

                  return (
                    <tr
                      key={item.id}
                      onClick={() => setInspectedId(item.id)}
                      className={`cursor-pointer transition-colors ${
                        isInspected
                          ? "bg-teal-400/[0.08]"
                          : "hover:bg-white/[0.03]"
                      }`}
                    >
                      <td className="py-3.5 pr-4 font-medium text-white">
                        <div className="flex items-center gap-2.5">
                          <FileIcon className="h-4 w-4 text-teal-300 shrink-0" />
                          <span className="truncate max-w-[220px]">
                            {item.name}
                          </span>
                          {isActive && (
                            <span className="rounded-full bg-teal-400/15 border border-teal-400/30 px-2 py-0.5 text-[10px] font-medium text-teal-200 shrink-0">
                              Active
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3.5 px-3 text-slate-300">{item.type}</td>
                      <td className="py-3.5 px-3 text-slate-200">
                        {item.rowsLabel}
                      </td>
                      <td className="py-3.5 px-3 text-slate-200">
                        {item.columns}
                      </td>
                      <td className="py-3.5 px-3 text-slate-400">
                        {item.sizeLabel}
                      </td>
                      <td className="py-3.5 px-3 text-slate-400">
                        {item.uploadedAt}
                      </td>
                      <td className="py-3.5 px-3">
                        <span
                          className={`inline-flex rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                            STATUS_BADGE_STYLES[item.status] ||
                            "border-white/[0.1] bg-white/[0.04] text-slate-300"
                          }`}
                        >
                          {item.status}
                        </span>
                      </td>
                      <td
                        className="py-3.5 pl-3 text-right"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => setInspectedId(item.id)}
                            title="Preview dataset"
                            className="inline-flex items-center gap-1 rounded-md border border-white/[0.09] bg-[#090d11] hover:border-teal-400/35 px-2 py-1 text-[11px] text-slate-200 transition-colors"
                          >
                            <Eye className="h-3 w-3 text-teal-300" />
                            <span>Preview</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => onSelectDataset(item.name)}
                            className="rounded-md border border-teal-400/25 bg-teal-400/[0.08] hover:bg-teal-400/[0.16] px-2 py-1 text-[11px] font-medium text-teal-200 transition-colors"
                          >
                            Select
                          </button>

                          <button
                            type="button"
                            onClick={() => handleDownloadDataset(item)}
                            title="Download file"
                            aria-label={`Download ${item.name}`}
                            className="rounded-md border border-transparent hover:border-white/[0.12] hover:bg-white/[0.05] p-1.5 text-slate-400 hover:text-white transition-colors"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </button>

                          {confirmDeleteId === item.id ? (
                            <button
                              type="button"
                              onClick={() => handleConfirmDelete(item.id)}
                              className="rounded-md border border-rose-400/40 bg-rose-500/20 px-2 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/30 transition-colors"
                            >
                              Confirm
                            </button>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(item.id)}
                              title="Delete dataset"
                              aria-label={`Delete ${item.name}`}
                              className="rounded-md border border-transparent hover:border-rose-400/25 hover:bg-rose-500/[0.08] p-1.5 text-slate-500 hover:text-rose-300 transition-colors"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              ) : (
                <tr>
                  <td
                    colSpan={8}
                    className="py-10 text-center text-xs text-slate-500"
                  >
                    {datasets.length === 0
                      ? "Your dataset library is empty. Upload a CSV or JSON file above to get started."
                      : "No datasets match your current search or filter criteria."}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Dataset Details & Preview Panel (When a dataset is clicked/inspected) */}
      {inspectedDataset && (
        <section
          aria-label="Dataset Details and Preview"
          className="iq-card flex flex-col gap-6"
        >
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-white/[0.07]">
            <div>
              <div className="flex items-center gap-2">
                <Database className="h-4 w-4 text-teal-300" />
                <h2 className="text-base font-semibold text-white">
                  {inspectedDataset.name}
                </h2>
                <span className="rounded-md border border-white/[0.08] bg-[#090d11] px-2 py-0.5 text-[11px] text-slate-300">
                  {inspectedDataset.type} · {inspectedDataset.sizeLabel}
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-1">
                Uploaded {inspectedDataset.uploadedAt} · Status:{" "}
                <span className="text-teal-200">{inspectedDataset.status}</span>
              </p>
            </div>

            {/* Workflow Actions: Clean Data, Generate Profile, Visualize */}
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => {
                  onSelectDataset(inspectedDataset.name);
                  onNavigate("cleaning");
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#090d11] hover:border-teal-400/35 px-3 py-2 text-xs font-medium text-slate-200 transition-colors"
              >
                <Sparkles className="h-3.5 w-3.5 text-teal-300" />
                <span>Clean Data</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  onSelectDataset(inspectedDataset.name);
                  onNavigate("intelligence");
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#090d11] hover:border-teal-400/35 px-3 py-2 text-xs font-medium text-slate-200 transition-colors"
              >
                <Brain className="h-3.5 w-3.5 text-teal-300" />
                <span>Generate Profile</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  onSelectDataset(inspectedDataset.name);
                  onNavigate("visualizations");
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-teal-400/30 bg-teal-400/[0.1] hover:bg-teal-400/[0.16] px-3 py-2 text-xs font-semibold text-teal-200 transition-colors"
              >
                <BarChart3 className="h-3.5 w-3.5 text-teal-300" />
                <span>Visualize</span>
              </button>
            </div>
          </div>

          {/* Dataset Stats Row: Rows, Columns, Missing Values, Duplicate Records */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="rounded-xl border border-white/[0.07] bg-[#090d11] p-4">
              <p className="text-[11px] text-slate-500">Rows / Columns</p>
              <p className="text-sm font-semibold text-white mt-1">
                {inspectedDataset.rowsLabel} rows · {inspectedDataset.columns} cols
              </p>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#090d11] p-4">
              <p className="text-[11px] text-slate-500">Missing Values</p>
              <p className="text-sm font-semibold text-amber-300 mt-1">
                {inspectedDataset.missingValues}
              </p>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#090d11] p-4">
              <p className="text-[11px] text-slate-500">Duplicate Records</p>
              <p className="text-sm font-semibold text-slate-100 mt-1">
                {inspectedDataset.duplicateRecords}
              </p>
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-[#090d11] p-4">
              <p className="text-[11px] text-slate-500">Schema Columns</p>
              <p className="text-sm font-semibold text-teal-300 mt-1">
                {inspectedDataset.schema.length} detected
              </p>
            </div>
          </div>

          {/* Column Names & Data Types */}
          {inspectedDataset.schema.length > 0 && (
            <div className="flex flex-col gap-2.5">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Columns &amp; Data Types
              </h3>
              <div className="flex flex-wrap gap-2">
                {inspectedDataset.schema.map((col) => (
                  <span
                    key={col.name}
                    className="inline-flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#090d11] px-3 py-1.5 text-xs"
                  >
                    <span className="font-medium text-slate-100">{col.name}</span>
                    <span className="font-mono text-[11px] text-teal-300">
                      {col.dtype}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Data Preview Table */}
          <div className="flex flex-col gap-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Data Preview (First {inspectedDataset.previewRows.length} Rows)
            </h3>

            {inspectedDataset.previewRows.length > 0 ? (
              <div className="overflow-x-auto rounded-xl border border-white/[0.07] bg-[#090d11]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.08] bg-[#0c1116] text-[11px] text-slate-400">
                      {Object.keys(inspectedDataset.previewRows[0]).map((key) => (
                        <th key={key} className="py-2.5 px-3.5 font-semibold">
                          {key}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {inspectedDataset.previewRows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-white/[0.02]">
                        {Object.values(row).map((val, cIdx) => (
                          <td
                            key={cIdx}
                            className="py-2.5 px-3.5 text-slate-300 whitespace-nowrap"
                          >
                            {String(val)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.07] bg-[#090d11] p-6 text-center text-xs text-slate-500">
                No preview rows available for this dataset.
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}