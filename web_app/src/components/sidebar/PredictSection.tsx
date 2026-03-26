import { useState, useCallback } from "react";
import { useAppState, useAppDispatch } from "../../store";
import {
  runPredict,
  generateTaskId,
  startProgressStream,
  cancelTask,
  recommendPredict,
  fetchRasterPreview,
} from "../../api/client";
import FileBrowserModal from "../FileBrowserModal";

export default function PredictSection() {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const [open, setOpen] = useState(true);
  const [browser, setBrowser] = useState<{
    open: boolean;
    field: string;
    mode: "file" | "directory";
    extensions?: string[];
  }>({ open: false, field: "", mode: "file" });

  const isRunning = state.running !== "idle";

  const setField = (field: string, value: any) =>
    dispatch({ type: "SET_PRED_FIELD", field, value });

  const openBrowser = (field: string, mode: "file" | "directory", extensions?: string[]) =>
    setBrowser({ open: true, field, mode, extensions });

  const onBrowserSelect = useCallback(
    (path: string) => {
      setField(browser.field, path);

      if (browser.field === "predInputPath") {
        // Auto-recommend
        recommendPredict(path).then((rec) => {
          if (rec.status === "ok") {
            dispatch({
              type: "APPLY_PRED_RECOMMEND",
              values: {
                predTileSize: rec.tileSize,
                predOverlap: rec.overlap,
                predNumThreads: rec.numThreads,
                predThreshold: rec.threshold,
              },
            });
            // Auto-set output path
            const stem = path.replace(/\.[^.]+$/, "");
            dispatch({
              type: "SET_PRED_FIELD",
              field: "predOutputPath",
              value: `${stem}_road_mask.tif`,
            });
            dispatch({
              type: "SET_STATUS",
              text: `Input ${rec.width}x${rec.height}: tile=${rec.tileSize}, overlap=${rec.overlap}`,
            });
          }
        }).catch(() => {});

        // Load preview
        fetchRasterPreview(path).then(({ blob, bounds }) => {
          if (bounds) {
            const [west, south, east, north] = bounds.split(",").map(Number);
            const url = URL.createObjectURL(blob);
            dispatch({
              type: "ADD_MAP_LAYER",
              layer: {
                id: `input-${Date.now()}`,
                name: path.split(/[\\/]/).pop() || "Input",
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
    },
    [browser.field, dispatch]
  );

  async function handleRun() {
    if (!state.predInputPath || !state.predCheckpointPath) {
      dispatch({ type: "SET_STATUS", text: "Select input image and checkpoint first" });
      return;
    }

    const taskId = generateTaskId();
    dispatch({ type: "SET_RUNNING", step: "predict", taskId });
    dispatch({ type: "SET_STATUS", text: "Running prediction..." });

    try {
      await runPredict({
        inputPath: state.predInputPath,
        checkpointPath: state.predCheckpointPath,
        outputPath: state.predOutputPath,
        tileSize: state.predTileSize,
        overlap: state.predOverlap,
        numThreads: state.predNumThreads,
        threshold: state.predThreshold,
        model: state.predModel,
        taskId,
      });

      startProgressStream(
        taskId,
        (evt) => {
          dispatch({ type: "SET_PROGRESS", progress: evt });
          if (evt.phase === "Error") {
            dispatch({ type: "SET_STATUS", text: `Predict error: ${evt.error || evt.message}` });
          }
        },
        () => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: "Prediction complete" });

          // Load result on map
          fetchRasterPreview(state.predOutputPath).then(({ blob, bounds }) => {
            if (bounds) {
              const [west, south, east, north] = bounds.split(",").map(Number);
              const url = URL.createObjectURL(blob);
              dispatch({
                type: "ADD_MAP_LAYER",
                layer: {
                  id: `mask-${Date.now()}`,
                  name: "Road Mask",
                  type: "road-mask",
                  url,
                  bounds: [[south, west], [north, east]],
                  visible: true,
                  opacity: 0.6,
                },
              });
            }
          }).catch(() => {});
        },
        (msg) => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: `Error: ${msg}` });
        }
      );
    } catch (e: any) {
      dispatch({ type: "SET_RUNNING", step: "idle" });
      dispatch({ type: "SET_STATUS", text: `Error: ${e.message}` });
    }
  }

  function handleStop() {
    if (state.currentTaskId) {
      cancelTask(state.currentTaskId);
      dispatch({ type: "SET_STATUS", text: "Cancelling prediction..." });
    }
  }

  return (
    <div className="section-panel">
      <div className="section-header" onClick={() => setOpen(!open)}>
        <span className="text-xs font-semibold text-surface-300">Predict</span>
        <span className="text-[10px] text-surface-500">{open ? "▾" : "▸"}</span>
      </div>

      {open && (
        <div className="section-body">
          {/* Input image */}
          <div>
            <label className="field-label">Input RGB GeoTIFF</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.predInputPath}
                onChange={(e) => setField("predInputPath", e.target.value)}
                placeholder="path/to/ortho_rgb.tif"
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("predInputPath", "file", [".tif", ".tiff"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Checkpoint */}
          <div>
            <label className="field-label">Checkpoint</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.predCheckpointPath}
                onChange={(e) => setField("predCheckpointPath", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("predCheckpointPath", "file", [".pt", ".pth"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Output */}
          <div>
            <label className="field-label">Output Mask GeoTIFF</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.predOutputPath}
                onChange={(e) => setField("predOutputPath", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("predOutputPath", "file", [".tif"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Model */}
          <div>
            <label className="field-label">Model</label>
            <select
              className="field-select"
              value={state.predModel}
              onChange={(e) => setField("predModel", e.target.value)}
            >
              <option value="auto">Auto (from checkpoint)</option>
              <option value="deeplabv3_resnet101">DeepLabV3-ResNet101</option>
              <option value="deeplabv3_resnet50">DeepLabV3-ResNet50</option>
              <option value="unet">UNet</option>
            </select>
          </div>

          {/* Parameters grid */}
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="field-label">Tile Size</label>
              <input
                className="field-input"
                type="number"
                value={state.predTileSize}
                onChange={(e) => setField("predTileSize", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Overlap</label>
              <input
                className="field-input"
                type="number"
                value={state.predOverlap}
                onChange={(e) => setField("predOverlap", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">CPU Threads</label>
              <input
                className="field-input"
                type="number"
                min="1"
                value={state.predNumThreads}
                onChange={(e) => setField("predNumThreads", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Threshold</label>
              <input
                className="field-input"
                type="number"
                step="0.05"
                min="0"
                max="1"
                value={state.predThreshold}
                onChange={(e) => setField("predThreshold", +e.target.value)}
              />
            </div>
          </div>

          {/* Actions */}
          <div className="flex gap-2 pt-1">
            <button className="btn-primary flex-1" onClick={handleRun} disabled={isRunning}>
              Start Prediction
            </button>
            <button
              className="btn-danger"
              onClick={handleStop}
              disabled={state.running !== "predict"}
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
