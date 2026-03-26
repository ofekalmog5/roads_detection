import React, { createContext, useContext, useReducer, type Dispatch } from "react";
import type { AppState, ProgressEvent, PipelineStep, MapLayer, DeviceInfo, ModelType, BufferMode } from "../types";

/* ── Initial state ───────────────────────────────────────────────── */

const cpuCount = navigator.hardwareConcurrency ?? 4;

export const initialState: AppState = {
  // Prepare data
  prepOrthoPath: "",
  prepShapefilePath: "",
  prepOutputDir: "data/train",
  prepTileSize: 512,
  prepOverlap: 64,
  prepBuffer: 2.0,
  prepBufferMode: "fixed",
  prepBufferField: "",
  prepMinPixels: 10,
  prepEmptyFraction: 0.1,
  prepWorkers: Math.max(1, cpuCount - 1),

  // Train (populated by /recommend-train when dataset is selected)
  trainImagesDir: "data/train/images",
  trainMasksDir: "data/train/masks",
  trainEpochs: 30,
  trainBatchSize: 4,
  trainLr: 0.0003,
  trainNumWorkers: 0,
  trainModel: "deeplabv3_resnet50",
  trainPretrainedBackbone: true,
  trainFreezeEpochs: 3,
  trainInitCheckpoint: "",
  trainOutputCheckpoint: "checkpoints/road_unet.pt",

  // Predict
  predInputPath: "",
  predCheckpointPath: "checkpoints/road_unet.pt",
  predOutputPath: "outputs/road_mask.tif",
  predTileSize: 512,
  predOverlap: 64,
  predNumThreads: Math.min(8, cpuCount),
  predThreshold: 0.5,
  predModel: "auto",

  // Map
  mapLayers: [],

  // Run state
  running: "idle",
  currentTaskId: null,
  progress: null,
  statusText: "Ready",
  logLines: [],

  // Device
  deviceInfo: null,
};

/* ── Action types ────────────────────────────────────────────────── */

export type Action =
  // Prepare data
  | { type: "SET_PREP_FIELD"; field: string; value: any }
  // Train
  | { type: "SET_TRAIN_FIELD"; field: string; value: any }
  // Predict
  | { type: "SET_PRED_FIELD"; field: string; value: any }
  // Map
  | { type: "ADD_MAP_LAYER"; layer: MapLayer }
  | { type: "REMOVE_MAP_LAYER"; id: string }
  | { type: "TOGGLE_MAP_LAYER"; id: string }
  | { type: "SET_LAYER_OPACITY"; id: string; opacity: number }
  | { type: "CLEAR_MAP_LAYERS" }
  // Run state
  | { type: "SET_RUNNING"; step: PipelineStep; taskId?: string }
  | { type: "SET_PROGRESS"; progress: ProgressEvent | null }
  | { type: "SET_STATUS"; text: string }
  | { type: "ADD_LOG"; line: string }
  | { type: "CLEAR_LOG" }
  // Device
  | { type: "SET_DEVICE_INFO"; info: DeviceInfo }
  // Bulk update (for recommendations)
  | { type: "APPLY_PREP_RECOMMEND"; values: Partial<AppState> }
  | { type: "APPLY_TRAIN_RECOMMEND"; values: Partial<AppState> }
  | { type: "APPLY_PRED_RECOMMEND"; values: Partial<AppState> };

/* ── Reducer ─────────────────────────────────────────────────────── */

function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "SET_PREP_FIELD":
      return { ...state, [action.field]: action.value };
    case "SET_TRAIN_FIELD":
      return { ...state, [action.field]: action.value };
    case "SET_PRED_FIELD":
      return { ...state, [action.field]: action.value };

    case "ADD_MAP_LAYER":
      return { ...state, mapLayers: [...state.mapLayers, action.layer] };
    case "REMOVE_MAP_LAYER":
      return { ...state, mapLayers: state.mapLayers.filter((l) => l.id !== action.id) };
    case "TOGGLE_MAP_LAYER":
      return {
        ...state,
        mapLayers: state.mapLayers.map((l) =>
          l.id === action.id ? { ...l, visible: !l.visible } : l
        ),
      };
    case "SET_LAYER_OPACITY":
      return {
        ...state,
        mapLayers: state.mapLayers.map((l) =>
          l.id === action.id ? { ...l, opacity: action.opacity } : l
        ),
      };
    case "CLEAR_MAP_LAYERS":
      return { ...state, mapLayers: [] };

    case "SET_RUNNING":
      return {
        ...state,
        running: action.step,
        currentTaskId: action.taskId ?? null,
        progress: action.step === "idle" ? null : state.progress,
      };
    case "SET_PROGRESS":
      return { ...state, progress: action.progress };
    case "SET_STATUS":
      return { ...state, statusText: action.text };
    case "ADD_LOG":
      return { ...state, logLines: [...state.logLines.slice(-500), action.line] };
    case "CLEAR_LOG":
      return { ...state, logLines: [] };

    case "SET_DEVICE_INFO":
      return { ...state, deviceInfo: action.info };

    case "APPLY_PREP_RECOMMEND":
      return { ...state, ...action.values };
    case "APPLY_TRAIN_RECOMMEND":
      return { ...state, ...action.values };
    case "APPLY_PRED_RECOMMEND":
      return { ...state, ...action.values };

    default:
      return state;
  }
}

/* ── Context ─────────────────────────────────────────────────────── */

const StateCtx = createContext<AppState>(initialState);
const DispatchCtx = createContext<Dispatch<Action>>(() => {});

export function StoreProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(reducer, initialState);
  return (
    <StateCtx.Provider value={state}>
      <DispatchCtx.Provider value={dispatch}>{children}</DispatchCtx.Provider>
    </StateCtx.Provider>
  );
}

export function useAppState() {
  return useContext(StateCtx);
}

export function useAppDispatch() {
  return useContext(DispatchCtx);
}
