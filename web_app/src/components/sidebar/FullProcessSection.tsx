import { useState } from "react";
import { useAppState, useAppDispatch } from "../../store";
import {
  runPrepareData,
  runTrain,
  runPredict,
  generateTaskId,
  startProgressStream,
  cancelTask,
  fetchRasterPreview,
} from "../../api/client";

/**
 * Run the full pipeline: Prepare Data → Train → Predict, sequentially.
 */
export default function FullProcessSection() {
  const state = useAppState();
  const dispatch = useAppDispatch();
  const [open, setOpen] = useState(false);

  const isRunning = state.running !== "idle";

  function waitForStream(
    taskId: string,
    step: string,
  ): Promise<void> {
    return new Promise((resolve, reject) => {
      startProgressStream(
        taskId,
        (evt) => dispatch({ type: "SET_PROGRESS", progress: evt }),
        () => resolve(),
        (msg) => reject(new Error(`${step}: ${msg}`)),
      );
    });
  }

  async function handleRunFull() {
    // ── Validate ──
    if (!state.prepOrthoPath || !state.prepShapefilePath) {
      dispatch({ type: "SET_STATUS", text: "Set Orthophoto and Shapefile in Prepare Data first" });
      return;
    }
    if (!state.predInputPath) {
      // Default predict input to the same ortho used for prepare
      dispatch({ type: "SET_PRED_FIELD", field: "predInputPath", value: state.prepOrthoPath });
    }

    try {
      // ── Step 1: Prepare Data ──
      const prepId = generateTaskId();
      dispatch({ type: "SET_RUNNING", step: "prepare", taskId: prepId });
      dispatch({ type: "SET_STATUS", text: "Full process: Preparing training data... (1/3)" });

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
        taskId: prepId,
      });
      await waitForStream(prepId, "Prepare");

      // Auto-update train paths
      const outDir = state.prepOutputDir;
      dispatch({ type: "SET_TRAIN_FIELD", field: "trainImagesDir", value: `${outDir}/images` });
      dispatch({ type: "SET_TRAIN_FIELD", field: "trainMasksDir", value: `${outDir}/masks` });

      // ── Step 2: Train ──
      const trainId = generateTaskId();
      dispatch({ type: "SET_RUNNING", step: "train", taskId: trainId });
      dispatch({ type: "SET_STATUS", text: "Full process: Training model... (2/3)" });

      await runTrain({
        imagesDir: `${outDir}/images`,
        masksDir: `${outDir}/masks`,
        epochs: state.trainEpochs,
        batchSize: state.trainBatchSize,
        lr: state.trainLr,
        numWorkers: state.trainNumWorkers,
        model: state.trainModel,
        pretrainedBackbone: state.trainPretrainedBackbone,
        freezeBackboneEpochs: state.trainFreezeEpochs,
        initCheckpoint: state.trainInitCheckpoint || undefined,
        outputCheckpoint: state.trainOutputCheckpoint,
        taskId: trainId,
      });
      await waitForStream(trainId, "Train");

      // Auto-update predict checkpoint
      dispatch({ type: "SET_PRED_FIELD", field: "predCheckpointPath", value: state.trainOutputCheckpoint });

      // ── Step 3: Predict ──
      const predId = generateTaskId();
      dispatch({ type: "SET_RUNNING", step: "predict", taskId: predId });
      dispatch({ type: "SET_STATUS", text: "Full process: Running prediction... (3/3)" });

      const predInput = state.predInputPath || state.prepOrthoPath;
      await runPredict({
        inputPath: predInput,
        checkpointPath: state.trainOutputCheckpoint,
        outputPath: state.predOutputPath,
        tileSize: state.predTileSize,
        overlap: state.predOverlap,
        numThreads: state.predNumThreads,
        threshold: state.predThreshold,
        model: state.predModel,
        taskId: predId,
      });
      await waitForStream(predId, "Predict");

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

      dispatch({ type: "SET_RUNNING", step: "idle" });
      dispatch({ type: "SET_STATUS", text: "Full process complete — Prepare → Train → Predict" });

    } catch (e: any) {
      dispatch({ type: "SET_RUNNING", step: "idle" });
      dispatch({ type: "SET_STATUS", text: `Full process error: ${e.message}` });
    }
  }

  function handleStop() {
    if (state.currentTaskId) {
      cancelTask(state.currentTaskId);
      dispatch({ type: "SET_STATUS", text: "Cancelling full process..." });
    }
  }

  return (
    <div className="section-panel">
      <div className="section-header" onClick={() => setOpen(!open)}>
        <span className="text-xs font-semibold text-amber-400">Run Full Process</span>
        <span className="text-[10px] text-surface-500">{open ? "▾" : "▸"}</span>
      </div>

      {open && (
        <div className="section-body">
          <p className="text-[10px] text-surface-400 mb-2">
            Runs the entire pipeline sequentially: <strong>Prepare Data → Train → Predict</strong>.
            Configure each step in its own section above, then click Run.
          </p>

          {/* Summary of what will run */}
          <div className="text-[10px] text-surface-500 space-y-0.5 mb-2 bg-surface-800/50 rounded p-2">
            <div>
              <span className="text-surface-400">1. Prepare:</span>{" "}
              {state.prepOrthoPath ? state.prepOrthoPath.split(/[\\/]/).pop() : <span className="text-red-400">not set</span>}
              {" + "}
              {state.prepShapefilePath ? state.prepShapefilePath.split(/[\\/]/).pop() : <span className="text-red-400">not set</span>}
            </div>
            <div>
              <span className="text-surface-400">2. Train:</span>{" "}
              {state.trainModel}
              {state.trainEpochs === 0 ? " (auto epochs)" : ` (${state.trainEpochs} epochs)`}
              {state.trainBatchSize === 0 ? ", auto batch" : `, batch=${state.trainBatchSize}`}
            </div>
            <div>
              <span className="text-surface-400">3. Predict:</span>{" "}
              {state.predInputPath
                ? state.predInputPath.split(/[\\/]/).pop()
                : state.prepOrthoPath
                  ? `(same ortho: ${state.prepOrthoPath.split(/[\\/]/).pop()})`
                  : <span className="text-red-400">not set</span>
              }
              {" → "}
              {state.predOutputPath.split(/[\\/]/).pop()}
            </div>
          </div>

          <div className="flex gap-2">
            <button
              className="btn-primary flex-1 !bg-amber-600 hover:!bg-amber-500"
              onClick={handleRunFull}
              disabled={isRunning || !state.prepOrthoPath || !state.prepShapefilePath}
            >
              Run Full Process
            </button>
            <button
              className="btn-danger"
              onClick={handleStop}
              disabled={!isRunning}
            >
              Stop
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
