import { useState, useCallback } from "react";
import { useAppState, useAppDispatch } from "../../store";
import {
  runPrepareData,
  generateTaskId,
  startProgressStream,
  cancelTask,
  recommendPrepare,
  fetchRasterPreview,
  fetchShapefileFields,
} from "../../api/client";
import FileBrowserModal from "../FileBrowserModal";

export default function PrepareDataSection() {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const [open, setOpen] = useState(true);
  const [browser, setBrowser] = useState<{
    open: boolean;
    field: string;
    mode: "file" | "directory";
    extensions?: string[];
  }>({ open: false, field: "", mode: "file" });
  const [shpInfo, setShpInfo] = useState<string | null>(null);

  const isRunning = state.running !== "idle";

  const setField = (field: string, value: any) =>
    dispatch({ type: "SET_PREP_FIELD", field, value });

  const openBrowser = (field: string, mode: "file" | "directory", extensions?: string[]) =>
    setBrowser({ open: true, field, mode, extensions });

  const onBrowserSelect = useCallback(
    (path: string) => {
      setField(browser.field, path);

      // Auto-recommend when ortho is selected
      if (browser.field === "prepOrthoPath") {
        recommendPrepare(path).then((rec) => {
          if (rec.status === "ok") {
            dispatch({
              type: "APPLY_PREP_RECOMMEND",
              values: {
                prepTileSize: rec.tileSize,
                prepOverlap: rec.overlap,
                prepBuffer: rec.buffer,
                prepMinPixels: rec.minRoadPixels,
                prepEmptyFraction: rec.emptyFraction,
                prepWorkers: rec.workers,
              },
            });
            dispatch({
              type: "SET_STATUS",
              text: `Ortho ${rec.width}x${rec.height}: tile=${rec.tileSize}, overlap=${rec.overlap}`,
            });
          }
        }).catch(() => {});

        // Load preview on map
        fetchRasterPreview(path).then(({ blob, bounds }) => {
          if (bounds) {
            const [west, south, east, north] = bounds.split(",").map(Number);
            const url = URL.createObjectURL(blob);
            dispatch({
              type: "ADD_MAP_LAYER",
              layer: {
                id: `ortho-${Date.now()}`,
                name: path.split(/[\\/]/).pop() || "Orthophoto",
                type: "raster-input",
                url,
                bounds: [[south, west], [north, east]],
                visible: true,
                opacity: 1.0,
              },
            });
          }
        }).catch(() => {});
      }

      // Auto-detect shapefile fields and recommend buffer mode
      if (browser.field === "prepShapefilePath") {
        fetchShapefileFields(path).then((res) => {
          if (res.status === "ok") {
            // Auto-select buffer mode based on available fields
            if (res.recommendedBufferMode) {
              setField("prepBufferMode", res.recommendedBufferMode);
            }
            // Build info string
            const fields = res.roadFields || {};
            const parts: string[] = [];
            if (fields.highway) parts.push(`highway: ${fields.highway.count} values`);
            if (fields.lanes) parts.push(`lanes: ${fields.lanes.count} values`);
            if (fields.width) parts.push(`width: ${fields.width.count} values`);
            const info = parts.length > 0
              ? `${res.featureCount} features — ${parts.join(", ")}`
              : `${res.featureCount} features (no road attribute fields)`;
            setShpInfo(info);

            dispatch({
              type: "SET_STATUS",
              text: res.bufferModeReason || info,
            });
          }
        }).catch(() => {});
      }
    },
    [browser.field, dispatch]
  );

  async function handleRun() {
    if (!state.prepOrthoPath || !state.prepShapefilePath) {
      dispatch({ type: "SET_STATUS", text: "Select Orthophoto and Shapefile first" });
      return;
    }

    const taskId = generateTaskId();
    dispatch({ type: "SET_RUNNING", step: "prepare", taskId });
    dispatch({ type: "SET_STATUS", text: "Preparing training data..." });

    try {
      await runPrepareData({
        orthoPath: state.prepOrthoPath,
        shapefilePath: state.prepShapefilePath,
        outputDir: state.prepOutputDir,
        tileSize: state.prepTileSize,
        overlap: state.prepOverlap,
        buffer: state.prepBuffer,
        bufferMode: state.prepBufferMode,
        bufferField: state.prepBufferField,
        minRoadPixels: state.prepMinPixels,
        emptyFraction: state.prepEmptyFraction,
        workers: state.prepWorkers,
        taskId,
      });

      startProgressStream(
        taskId,
        (evt) => {
          dispatch({ type: "SET_PROGRESS", progress: evt });
          if (evt.phase === "Error") {
            dispatch({ type: "SET_STATUS", text: `Prepare error: ${evt.error || evt.message}` });
          }
        },
        () => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: "Data preparation complete" });
          // Auto-update train paths
          const outDir = state.prepOutputDir;
          dispatch({ type: "SET_TRAIN_FIELD", field: "trainImagesDir", value: `${outDir}/images` });
          dispatch({ type: "SET_TRAIN_FIELD", field: "trainMasksDir", value: `${outDir}/masks` });
        },
        (msg) => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: `Prepare failed: ${msg}` });
        }
      );
    } catch (e: any) {
      dispatch({ type: "SET_RUNNING", step: "idle" });
      dispatch({ type: "SET_STATUS", text: `Prepare failed: ${e.message}` });
    }
  }

  function handleStop() {
    if (state.currentTaskId) {
      cancelTask(state.currentTaskId);
      dispatch({ type: "SET_STATUS", text: "Cancelling..." });
    }
  }

  return (
    <div className="section-panel">
      <div className="section-header" onClick={() => setOpen(!open)}>
        <span className="text-xs font-semibold text-surface-300">Prepare Data</span>
        <span className="text-[10px] text-surface-500">{open ? "▾" : "▸"}</span>
      </div>

      {open && (
        <div className="section-body">
          <p className="text-[10px] text-surface-500 mb-1">
            Shapefile + Orthophoto (GeoTIFF) → tiled training data.
            Attribute mode uses highway/lanes/width fields for per-feature buffer widths.
          </p>

          {/* Orthophoto */}
          <div>
            <label className="field-label">Orthophoto (GeoTIFF)</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.prepOrthoPath}
                onChange={(e) => setField("prepOrthoPath", e.target.value)}
                placeholder="path/to/orthophoto.tif"
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("prepOrthoPath", "file", [".tif", ".tiff"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Shapefile */}
          <div>
            <label className="field-label">Shapefile (.shp / .geojson / .gpkg)</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.prepShapefilePath}
                onChange={(e) => setField("prepShapefilePath", e.target.value)}
                placeholder="path/to/roads.shp"
              />
              <button
                className="btn-browse"
                onClick={() =>
                  openBrowser("prepShapefilePath", "file", [".shp", ".geojson", ".json", ".gpkg"])
                }
              >
                Browse
              </button>
            </div>
            {shpInfo && (
              <p className="text-[10px] text-primary-400 mt-0.5">{shpInfo}</p>
            )}
          </div>

          {/* Output directory */}
          <div>
            <label className="field-label">Output Directory</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.prepOutputDir}
                onChange={(e) => setField("prepOutputDir", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("prepOutputDir", "directory")}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Parameters grid */}
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="field-label">Tile Size (px)</label>
              <input
                className="field-input"
                type="number"
                value={state.prepTileSize}
                onChange={(e) => setField("prepTileSize", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Overlap (px)</label>
              <input
                className="field-input"
                type="number"
                value={state.prepOverlap}
                onChange={(e) => setField("prepOverlap", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Buffer Mode</label>
              <select
                className="field-input"
                value={state.prepBufferMode}
                onChange={(e) => setField("prepBufferMode", e.target.value)}
              >
                <option value="fixed">Fixed (uniform)</option>
                <option value="attribute">Attribute (auto: highway/lanes/width)</option>
                <option value="field">Custom Field (user-specified)</option>
              </select>
            </div>
            {state.prepBufferMode === "fixed" && (
              <div>
                <label className="field-label">Road Buffer (m)</label>
                <input
                  className="field-input"
                  type="number"
                  step="0.5"
                  value={state.prepBuffer}
                  onChange={(e) => setField("prepBuffer", +e.target.value)}
                />
              </div>
            )}
            {state.prepBufferMode === "field" && (
              <div>
                <label className="field-label">Field Name</label>
                <input
                  className="field-input"
                  value={state.prepBufferField}
                  onChange={(e) => setField("prepBufferField", e.target.value)}
                  placeholder="e.g. width, lanes, highway"
                />
                <p className="text-[10px] text-surface-400 mt-0.5">
                  Numeric values = road width in meters. Text values (e.g. "primary") = looked up in highway table.
                  Null/empty → fallback {state.prepBuffer}m.
                </p>
              </div>
            )}
            {(state.prepBufferMode === "field" || state.prepBufferMode === "attribute") && (
              <div>
                <label className="field-label">Fallback Buffer (m)</label>
                <input
                  className="field-input"
                  type="number"
                  step="0.5"
                  value={state.prepBuffer}
                  onChange={(e) => setField("prepBuffer", +e.target.value)}
                />
              </div>
            )}
            {state.prepBufferMode === "attribute" && (
              <div className="col-span-2">
                <p className="text-[10px] text-surface-400">
                  Auto-priority: width field → lanes × 3.25m → highway type lookup → fallback.
                  (motorway=14m, trunk=12m, primary=10m, secondary=8m, residential=5m)
                </p>
              </div>
            )}
            <div>
              <label className="field-label">Min Road Pixels</label>
              <input
                className="field-input"
                type="number"
                value={state.prepMinPixels}
                onChange={(e) => setField("prepMinPixels", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Empty Tile Fraction</label>
              <input
                className="field-input"
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={state.prepEmptyFraction}
                onChange={(e) => setField("prepEmptyFraction", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Workers</label>
              <input
                className="field-input"
                type="number"
                min="1"
                value={state.prepWorkers}
                onChange={(e) => setField("prepWorkers", +e.target.value)}
              />
            </div>
          </div>

          {/* Actions */}
          <div className="flex gap-2 pt-1">
            <button
              className="btn-primary flex-1"
              onClick={handleRun}
              disabled={isRunning}
            >
              Prepare Data
            </button>
            <button
              className="btn-danger"
              onClick={handleStop}
              disabled={state.running !== "prepare"}
            >
              Stop
            </button>
          </div>
        </div>
      )}

      <FileBrowserModal
        open={browser.open}
        title={`Select ${browser.mode === "directory" ? "Directory" : "File"}`}
        mode={browser.mode}
        extensions={browser.extensions}
        onSelect={onBrowserSelect}
        onClose={() => setBrowser({ ...browser, open: false })}
      />
    </div>
  );
}
