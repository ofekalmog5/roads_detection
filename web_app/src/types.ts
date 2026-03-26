/* ── Domain types for Road Detection ─────────────────────────── */

export type BufferMode = "fixed" | "attribute" | "field";

export interface PrepareDataParams {
  orthoPath: string;
  shapefilePath: string;
  outputDir: string;
  tileSize: number;
  overlap: number;
  buffer: number;
  bufferMode: BufferMode;
  bufferField: string;
  minRoadPixels: number;
  emptyFraction: number;
  workers: number;
}

export interface TrainParams {
  imagesDir: string;
  masksDir: string;
  epochs: number;
  batchSize: number;
  lr: number;
  numWorkers: number;
  model: ModelType;
  pretrainedBackbone: boolean;
  freezeBackboneEpochs: number;
  initCheckpoint: string;
  outputCheckpoint: string;
}

export interface PredictParams {
  inputPath: string;
  checkpointPath: string;
  outputPath: string;
  tileSize: number;
  overlap: number;
  numThreads: number;
  threshold: number;
  model: string;
}

export type ModelType = "unet" | "deeplabv3_resnet50" | "deeplabv3_resnet101";

export interface ProgressEvent {
  phase: string;
  done: number;
  total: number;
  /** Training-specific fields */
  epoch?: number;
  totalEpochs?: number;
  batchDone?: number;
  batchTotal?: number;
  trainLoss?: number;
  valLoss?: number;
  message?: string;
  /** Error output from subprocess (last lines of stdout) */
  error?: string;
  /** Auto-detected parameters (sent once at training start) */
  autoParams?: {
    epochs: number;
    batchSize: number;
    lr: number;
    workers: number;
  };
}

export type PipelineStep = "idle" | "prepare" | "train" | "predict";

export interface DeviceInfo {
  cuda: boolean;
  device: string;
  gpuName: string;
  cpuCount: number;
}

export interface RasterInfo {
  status: string;
  width: number;
  height: number;
  bands: number;
  crs: string | null;
  bounds: { left: number; bottom: number; right: number; top: number };
  wgs84Bounds: { west: number; south: number; east: number; north: number } | null;
}

export interface DirEntry {
  name: string;
  path: string;
  isDir: boolean;
  ext: string;
  size: number;
}

export interface MapLayer {
  id: string;
  name: string;
  type: "raster-input" | "road-mask" | "overlay";
  url: string;
  bounds: [[number, number], [number, number]] | null;
  visible: boolean;
  opacity: number;
}

/* ── App state ──────────────────────────────────────────────────── */

export interface AppState {
  // Prepare data
  prepOrthoPath: string;
  prepShapefilePath: string;
  prepOutputDir: string;
  prepTileSize: number;
  prepOverlap: number;
  prepBuffer: number;
  prepBufferMode: BufferMode;
  prepBufferField: string;
  prepMinPixels: number;
  prepEmptyFraction: number;
  prepWorkers: number;

  // Train
  trainImagesDir: string;
  trainMasksDir: string;
  trainEpochs: number;
  trainBatchSize: number;
  trainLr: number;
  trainNumWorkers: number;
  trainModel: ModelType;
  trainPretrainedBackbone: boolean;
  trainFreezeEpochs: number;
  trainInitCheckpoint: string;
  trainOutputCheckpoint: string;

  // Predict
  predInputPath: string;
  predCheckpointPath: string;
  predOutputPath: string;
  predTileSize: number;
  predOverlap: number;
  predNumThreads: number;
  predThreshold: number;
  predModel: string;

  // Map
  mapLayers: MapLayer[];

  // Run state
  running: PipelineStep;
  currentTaskId: string | null;
  progress: ProgressEvent | null;
  statusText: string;
  logLines: string[];

  // Device
  deviceInfo: DeviceInfo | null;
}
