import { useState, useCallback } from "react";
import { useAppState, useAppDispatch } from "../../store";
import {
  runTrain,
  generateTaskId,
  startProgressStream,
  cancelTask,
  recommendTrain,
} from "../../api/client";
import FileBrowserModal from "../FileBrowserModal";
import type { ModelType } from "../../types";

const MODEL_OPTIONS: { value: ModelType; label: string; desc: string }[] = [
  { value: "deeplabv3_resnet101", label: "DeepLabV3-ResNet101", desc: "Best for large datasets (200+)" },
  { value: "deeplabv3_resnet50", label: "DeepLabV3-ResNet50", desc: "Recommended (40-200 tiles)" },
  { value: "unet", label: "UNet", desc: "Lightweight, good for small datasets" },
];

export default function TrainSection() {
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
    dispatch({ type: "SET_TRAIN_FIELD", field, value });

  const openBrowser = (field: string, mode: "file" | "directory", extensions?: string[]) =>
    setBrowser({ open: true, field, mode, extensions });

  const onBrowserSelect = useCallback(
    (path: string) => {
      setField(browser.field, path);

      // Auto-recommend when images/masks dir selected
      if (browser.field === "trainImagesDir" || browser.field === "trainMasksDir") {
        const imagesDir = browser.field === "trainImagesDir" ? path : state.trainImagesDir;
        const masksDir = browser.field === "trainMasksDir" ? path : state.trainMasksDir;
        if (imagesDir && masksDir) {
          recommendTrain(imagesDir, masksDir).then((rec) => {
            if (rec.status === "ok") {
              dispatch({
                type: "APPLY_TRAIN_RECOMMEND",
                values: {
                  trainModel: rec.model,
                  trainBatchSize: rec.batchSize,
                  trainEpochs: rec.epochs,
                  trainLr: rec.lr,
                  trainPretrainedBackbone: rec.pretrainedBackbone,
                  trainFreezeEpochs: rec.freezeBackboneEpochs,
                  trainNumWorkers: rec.numWorkers,
                },
              });
              dispatch({
                type: "SET_STATUS",
                text: `Dataset: ${rec.paired} pairs → ${rec.model}, epochs=${rec.epochs}, batch=${rec.batchSize}, lr=${rec.lr}`,
              });
            }
          }).catch(() => {});
        }
      }
    },
    [browser.field, state.trainImagesDir, state.trainMasksDir, dispatch]
  );

  async function handleRun() {
    if (!state.trainImagesDir || !state.trainMasksDir) {
      dispatch({ type: "SET_STATUS", text: "Select Images and Masks directories first" });
      return;
    }

    const taskId = generateTaskId();
    dispatch({ type: "SET_RUNNING", step: "train", taskId });
    dispatch({ type: "SET_STATUS", text: "Training model..." });

    try {
      await runTrain({
        imagesDir: state.trainImagesDir,
        masksDir: state.trainMasksDir,
        epochs: state.trainEpochs,
        batchSize: state.trainBatchSize,
        lr: state.trainLr,
        numWorkers: state.trainNumWorkers,
        model: state.trainModel,
        pretrainedBackbone: state.trainPretrainedBackbone,
        freezeBackboneEpochs: state.trainFreezeEpochs,
        initCheckpoint: state.trainInitCheckpoint || undefined,
        outputCheckpoint: state.trainOutputCheckpoint,
        taskId,
      });

      startProgressStream(
        taskId,
        (evt) => {
          dispatch({ type: "SET_PROGRESS", progress: evt });
          // Show error output in status if phase is Error
          if (evt.phase === "Error") {
            const errDetail = evt.error || evt.message || "Unknown error";
            dispatch({ type: "SET_STATUS", text: `Train error: ${errDetail}` });
          }
        },
        () => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: "Training complete — checkpoint saved" });
          dispatch({
            type: "SET_PRED_FIELD",
            field: "predCheckpointPath",
            value: state.trainOutputCheckpoint,
          });
        },
        (msg) => {
          dispatch({ type: "SET_RUNNING", step: "idle" });
          dispatch({ type: "SET_STATUS", text: `Train failed: ${msg}` });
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
      dispatch({ type: "SET_STATUS", text: "Cancelling training..." });
    }
  }

  return (
    <div className="section-panel">
      <div className="section-header" onClick={() => setOpen(!open)}>
        <span className="text-xs font-semibold text-surface-300">Train</span>
        <span className="text-[10px] text-surface-500">{open ? "▾" : "▸"}</span>
      </div>

      {open && (
        <div className="section-body">
          <p className="text-[10px] text-surface-500 mb-1">
            Values auto-detected from GPU/RAM and dataset. Edit to override.
            AMP + LR scheduling + early stopping enabled automatically.
          </p>

          {/* Images dir */}
          <div>
            <label className="field-label">Images Directory</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.trainImagesDir}
                onChange={(e) => setField("trainImagesDir", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("trainImagesDir", "directory")}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Masks dir */}
          <div>
            <label className="field-label">Masks Directory</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.trainMasksDir}
                onChange={(e) => setField("trainMasksDir", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("trainMasksDir", "directory")}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Model selection */}
          <div>
            <label className="field-label">Model</label>
            <select
              className="field-select"
              value={state.trainModel}
              onChange={(e) => setField("trainModel", e.target.value)}
            >
              {MODEL_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label} — {opt.desc}
                </option>
              ))}
            </select>
          </div>

          {/* Parameters grid */}
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="field-label">Epochs</label>
              <input
                className="field-input"
                type="number"
                min="1"
                value={state.trainEpochs}
                onChange={(e) => setField("trainEpochs", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Batch Size</label>
              <input
                className="field-input"
                type="number"
                min="1"
                value={state.trainBatchSize}
                onChange={(e) => setField("trainBatchSize", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Learning Rate</label>
              <input
                className="field-input"
                type="number"
                step="0.0001"
                min="0.00001"
                value={state.trainLr}
                onChange={(e) => setField("trainLr", +e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Num Workers</label>
              <input
                className="field-input"
                type="number"
                min="0"
                value={state.trainNumWorkers}
                onChange={(e) => setField("trainNumWorkers", +e.target.value)}
              />
            </div>
          </div>

          {/* Pretrained backbone */}
          <div className="flex items-center gap-2">
            <input
              type="checkbox"
              id="pretrained"
              checked={state.trainPretrainedBackbone}
              onChange={(e) => setField("trainPretrainedBackbone", e.target.checked)}
              className="rounded"
            />
            <label htmlFor="pretrained" className="text-xs text-surface-300">
              Use pretrained backbone (recommended)
            </label>
          </div>

          {/* Freeze epochs */}
          <div>
            <label className="field-label">Freeze Backbone Epochs</label>
            <input
              className="field-input"
              type="number"
              min="0"
              value={state.trainFreezeEpochs}
              onChange={(e) => setField("trainFreezeEpochs", +e.target.value)}
            />
          </div>

          {/* Init checkpoint */}
          <div>
            <label className="field-label">Init Checkpoint (optional, for fine-tuning)</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.trainInitCheckpoint}
                onChange={(e) => setField("trainInitCheckpoint", e.target.value)}
                placeholder="(optional)"
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("trainInitCheckpoint", "file", [".pt", ".pth"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Output checkpoint */}
          <div>
            <label className="field-label">Output Checkpoint</label>
            <div className="flex gap-1">
              <input
                className="field-input flex-1"
                value={state.trainOutputCheckpoint}
                onChange={(e) => setField("trainOutputCheckpoint", e.target.value)}
              />
              <button
                className="btn-browse"
                onClick={() => openBrowser("trainOutputCheckpoint", "file", [".pt"])}
              >
                Browse
              </button>
            </div>
          </div>

          {/* Actions */}
          <div className="flex gap-2 pt-1">
            <button className="btn-primary flex-1" onClick={handleRun} disabled={isRunning}>
              Start Training
            </button>
            <button
              className="btn-danger"
              onClick={handleStop}
              disabled={state.running !== "train"}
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
