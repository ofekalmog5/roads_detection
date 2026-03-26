import { useEffect, useState, useRef } from "react";
import { listDir } from "../api/client";
import type { DirEntry } from "../types";

interface Props {
  open: boolean;
  title: string;
  mode: "file" | "directory";
  extensions?: string[];
  initialPath?: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}

export default function FileBrowserModal({
  open,
  title,
  mode,
  extensions,
  initialPath,
  onSelect,
  onClose,
}: Props) {
  const [loadedPath, setLoadedPath] = useState(initialPath || "C:\\");
  const [inputPath, setInputPath] = useState(initialPath || "C:\\");
  const [entries, setEntries] = useState<DirEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const didInitRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!open) {
      didInitRef.current = false;
      // Abort any in-flight request when modal closes
      abortRef.current?.abort();
      return;
    }
    if (!didInitRef.current) {
      didInitRef.current = true;
    }
    fetchDir(loadedPath);
  }, [open, loadedPath]);

  async function fetchDir(path: string) {
    // Cancel previous request
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError("");
    try {
      const res = await listDir(path, mode === "file" ? extensions : undefined);
      if (controller.signal.aborted) return;
      if (res.status === "ok") {
        setEntries(res.entries);
        setInputPath(res.path);
      } else {
        setError(res.path || "Failed to load directory");
      }
    } catch (e: any) {
      if (controller.signal.aborted) return;
      setError(e.message);
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }

  function navigateTo(path: string) {
    setLoadedPath(path);
    setInputPath(path);
  }

  function navigateUp() {
    const parent = loadedPath.replace(/[\\/][^\\/]*$/, "") || "C:\\";
    navigateTo(parent);
  }

  function handlePathSubmit() {
    if (inputPath && inputPath !== loadedPath) {
      setLoadedPath(inputPath);
    }
  }

  function handleEntryClick(entry: DirEntry) {
    if (entry.isDir) {
      navigateTo(entry.path);
    } else if (mode === "file") {
      onSelect(entry.path);
      onClose();
    }
  }

  function handleSelectDir() {
    if (mode === "directory") {
      onSelect(loadedPath);
      onClose();
    }
  }

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 flex items-center justify-center bg-black/60"
      style={{ zIndex: 10000 }}
    >
      <div className="bg-surface-800 border border-surface-600 rounded-lg shadow-xl w-[600px] max-h-[500px] flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-2 border-b border-surface-700">
          <h3 className="text-sm font-semibold text-surface-200">{title}</h3>
          <button onClick={onClose} className="text-surface-400 hover:text-surface-200 text-lg">&times;</button>
        </div>

        {/* Path bar */}
        <div className="flex items-center gap-2 px-4 py-2 border-b border-surface-700">
          <button onClick={navigateUp} className="btn-secondary text-[10px] px-2 py-0.5">Up</button>
          <input
            className="field-input flex-1 text-[11px]"
            value={inputPath}
            onChange={(e) => setInputPath(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handlePathSubmit()}
          />
          <button onClick={handlePathSubmit} className="btn-secondary text-[10px] px-2 py-0.5">Go</button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto px-2 py-1 min-h-[200px]">
          {loading && <p className="text-xs text-surface-400 p-2">Loading...</p>}
          {error && <p className="text-xs text-red-400 p-2">{error}</p>}
          {!loading && !error && entries.length === 0 && (
            <p className="text-xs text-surface-500 p-2">Empty directory</p>
          )}
          {!loading &&
            entries.map((entry) => (
              <button
                key={entry.path}
                onClick={() => handleEntryClick(entry)}
                className="flex items-center gap-2 w-full px-2 py-1 rounded hover:bg-surface-700/50 text-left"
              >
                <span className="text-[11px]">{entry.isDir ? "\u{1F4C1}" : "\u{1F4C4}"}</span>
                <span className="text-xs text-surface-200 truncate flex-1">{entry.name}</span>
                {!entry.isDir && (
                  <span className="text-[10px] text-surface-500">
                    {entry.size >= 1048576
                      ? `${(entry.size / 1048576).toFixed(1)} MB`
                      : `${(entry.size / 1024).toFixed(0)} KB`}
                  </span>
                )}
              </button>
            ))}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 px-4 py-2 border-t border-surface-700">
          {mode === "directory" && (
            <button onClick={handleSelectDir} className="btn-primary">
              Select This Directory
            </button>
          )}
          <button onClick={onClose} className="btn-secondary">Cancel</button>
        </div>
      </div>
    </div>
  );
}
