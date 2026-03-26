from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import rasterio
import torch


def get_python_executable() -> str:
    """Get the correct Python executable path, preferring venv if available."""
    # If running from venv, sys.executable should work
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        return sys.executable
    
    # Otherwise, try to find venv python in project directory
    venv_python = Path(__file__).parent / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists():
        return str(venv_python)
    
    return sys.executable


DATASET_LINKS = [
    (
        "Massachusetts Roads (מומלץ להתחלה)",
        "https://www.cs.toronto.edu/~vmnih/data/",
        "Dataset קלאסי ויציב מאוד ל-road segmentation.",
    ),
    (
        "SpaceNet Datasets",
        "https://spacenet.ai/datasets/",
        "Dataset גדול ומתקדם, כולל תרחישי כבישים באיכות גבוהה.",
    ),
]


class RoadApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Road Detection - RGB Orthophoto")
        self.geometry("980x700")
        self.minsize(900, 620)

        self.project_root = Path(__file__).resolve().parent
        self.current_process: subprocess.Popen[str] | None = None
        
        # Open log file for writing
        self.log_file_path = self.project_root / "app_log.txt"
        self.log_file = open(self.log_file_path, "w", encoding="utf-8")

        self._build_ui()
        
        # Log startup info after UI is built
        self.log("=== Road Detection App Started ===")
        self.log(f"Log file: {self.log_file_path}")
        
        # Handle window close to cleanup log file
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _build_ui(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.prepare_tab = ttk.Frame(notebook)
        self.train_tab = ttk.Frame(notebook)
        self.predict_tab = ttk.Frame(notebook)
        self.datasets_tab = ttk.Frame(notebook)

        notebook.add(self.prepare_tab, text="Prepare Data")
        notebook.add(self.train_tab, text="Train")
        notebook.add(self.predict_tab, text="Predict")
        notebook.add(self.datasets_tab, text="Datasets")

        self._build_prepare_tab()
        self._build_train_tab()
        self._build_predict_tab()
        self._build_datasets_tab()

        log_frame = ttk.LabelFrame(self, text="Log")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.log_text = tk.Text(log_frame, height=10, wrap="word")
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _build_prepare_tab(self) -> None:
        frame = self.prepare_tab

        info = ttk.Label(
            frame,
            text="הכנת דאטה לאימון: ספק Shapefile עם כבישים + Orthophoto (GeoTIFF)",
            font=("Segoe UI", 10),
        )
        info.grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(10, 4))

        self.prep_ortho = tk.StringVar(value="")
        self.prep_shapefile = tk.StringVar(value="")
        self.prep_output_dir = tk.StringVar(value=str(self.project_root / "data/train"))
        self.prep_tile_size = tk.StringVar(value="512")
        self.prep_overlap = tk.StringVar(value="64")
        self.prep_buffer = tk.StringVar(value="2.0")
        self.prep_buffer_mode = tk.StringVar(value="fixed")
        self.prep_min_pixels = tk.StringVar(value="10")
        self.prep_empty_frac = tk.StringVar(value="0.1")
        self.prep_workers = tk.StringVar(value=str(max(1, min(8, (os.cpu_count() or 4) - 1))))

        self._add_labeled_entry(frame, "Orthophoto (GeoTIFF)", self.prep_ortho, 1, open_file=True)
        self._add_shapefile_entry(frame, "Shapefile (.shp)", self.prep_shapefile, 2)
        self._add_labeled_entry(frame, "Output Directory", self.prep_output_dir, 3, select_dir=True)
        self._add_labeled_entry(frame, "Tile Size (px)", self.prep_tile_size, 4)
        self._add_labeled_entry(frame, "Overlap (px)", self.prep_overlap, 5)
        self._add_labeled_entry(frame, "Road Buffer (m)", self.prep_buffer, 6)
        ttk.Label(frame, text="Buffer Mode").grid(row=7, column=0, sticky="w", padx=10, pady=8)
        ttk.Combobox(frame, textvariable=self.prep_buffer_mode, values=["fixed", "attribute"], state="readonly", width=35).grid(
            row=7, column=1, sticky="w", padx=10, pady=8
        )
        self._add_labeled_entry(frame, "Min Road Pixels", self.prep_min_pixels, 8)
        self._add_labeled_entry(frame, "Empty Tile Fraction", self.prep_empty_frac, 9)
        self._add_labeled_entry(frame, "Workers", self.prep_workers, 10)

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=11, column=0, columnspan=3, sticky="w", padx=10, pady=12)
        ttk.Button(btn_frame, text="Prepare Data", command=self.start_prepare_data).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Max Threads", command=self.apply_max_threads).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Stop", command=self.stop_current_process).pack(side=tk.LEFT)

    def _add_shapefile_entry(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        row: int,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=8)
        entry = ttk.Entry(parent, textvariable=variable, width=90)
        entry.grid(row=row, column=1, sticky="we", padx=10, pady=8)
        ttk.Button(
            parent,
            text="Browse",
            command=lambda: self._choose_shapefile(variable),
        ).grid(row=row, column=2, padx=10, pady=8)
        parent.grid_columnconfigure(1, weight=1)

    def _choose_shapefile(self, variable: tk.StringVar) -> None:
        selected = filedialog.askopenfilename(
            initialdir=self.project_root,
            title="Select Shapefile",
            filetypes=[
                ("Shapefiles", "*.shp"),
                ("GeoJSON", "*.geojson *.json"),
                ("GeoPackage", "*.gpkg"),
                ("All Files", "*.*"),
            ],
        )
        if selected:
            variable.set(selected)
            self._auto_recommend_for_variable(variable)

    def _build_train_tab(self) -> None:
        frame = self.train_tab

        self.train_images_dir = tk.StringVar(value=str(self.project_root / "data/train/images"))
        self.train_masks_dir = tk.StringVar(value=str(self.project_root / "data/train/masks"))
        self.train_epochs = tk.StringVar(value="30")
        self.train_batch = tk.StringVar(value="4")
        self.train_lr = tk.StringVar(value="0.001")
        self.train_workers = tk.StringVar(value=str(max(0, min(8, (os.cpu_count() or 4) - 1))))
        self.train_model = tk.StringVar(value="deeplabv3_resnet50")
        self.train_pretrained = tk.BooleanVar(value=True)
        self.train_freeze_epochs = tk.StringVar(value="3")
        self.train_init_checkpoint = tk.StringVar(value="")
        self.train_output = tk.StringVar(value=str(self.project_root / "checkpoints/road_unet.pt"))

        self._add_labeled_entry(frame, "Images Dir", self.train_images_dir, 0, select_dir=True)
        self._add_labeled_entry(frame, "Masks Dir", self.train_masks_dir, 1, select_dir=True)
        self._add_labeled_entry(frame, "Epochs", self.train_epochs, 2)
        self._add_labeled_entry(frame, "Batch Size", self.train_batch, 3)
        self._add_labeled_entry(frame, "Num Workers", self.train_workers, 4)
        self._add_labeled_entry(frame, "Learning Rate", self.train_lr, 5)
        ttk.Label(frame, text="Model").grid(row=6, column=0, sticky="w", padx=10, pady=8)
        ttk.Combobox(frame, textvariable=self.train_model, values=["deeplabv3_resnet101", "deeplabv3_resnet50", "unet"], state="readonly", width=35).grid(
            row=6, column=1, sticky="w", padx=10, pady=8
        )
        ttk.Checkbutton(frame, text="Use pretrained backbone", variable=self.train_pretrained).grid(row=7, column=1, sticky="w", padx=10, pady=8)
        self._add_labeled_entry(frame, "Freeze Backbone Epochs", self.train_freeze_epochs, 8)
        self._add_labeled_entry(frame, "Init Checkpoint (Optional)", self.train_init_checkpoint, 9, open_file=True)
        self._add_labeled_entry(frame, "Output Checkpoint", self.train_output, 10, save_file=True)

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=11, column=0, columnspan=3, sticky="w", padx=10, pady=12)

        ttk.Button(btn_frame, text="Start Training", command=self.start_training).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Max Threads", command=self.apply_max_threads).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Stop", command=self.stop_current_process).pack(side=tk.LEFT)

    def _build_predict_tab(self) -> None:
        frame = self.predict_tab

        self.pred_input = tk.StringVar(value=str(self.project_root / "data/inference/ortho_rgb.tif"))
        self.pred_checkpoint = tk.StringVar(value=str(self.project_root / "checkpoints/road_unet.pt"))
        self.pred_output = tk.StringVar(value=str(self.project_root / "outputs/road_mask.tif"))
        self.pred_tile = tk.StringVar(value="512")
        self.pred_overlap = tk.StringVar(value="64")
        self.pred_threads = tk.StringVar(value=str(max(1, min(8, os.cpu_count() or 4))))
        self.pred_threshold = tk.StringVar(value="0.5")
        self.pred_model = tk.StringVar(value="auto")

        self._add_labeled_entry(frame, "Input RGB GeoTIFF", self.pred_input, 0, open_file=True)
        self._add_labeled_entry(frame, "Checkpoint", self.pred_checkpoint, 1, open_file=True)
        self._add_labeled_entry(frame, "Output Mask GeoTIFF", self.pred_output, 2, save_file=True)
        self._add_labeled_entry(frame, "Tile Size", self.pred_tile, 3)
        self._add_labeled_entry(frame, "Overlap", self.pred_overlap, 4)
        self._add_labeled_entry(frame, "CPU Threads", self.pred_threads, 5)
        self._add_labeled_entry(frame, "Threshold", self.pred_threshold, 6)
        ttk.Label(frame, text="Model").grid(row=7, column=0, sticky="w", padx=10, pady=8)
        ttk.Combobox(frame, textvariable=self.pred_model, values=["auto", "deeplabv3_resnet101", "deeplabv3_resnet50", "unet"], state="readonly", width=35).grid(
            row=7, column=1, sticky="w", padx=10, pady=8
        )

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=8, column=0, columnspan=3, sticky="w", padx=10, pady=12)

        ttk.Button(btn_frame, text="Start Prediction", command=self.start_prediction).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Max Threads", command=self.apply_max_threads).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_frame, text="Stop", command=self.stop_current_process).pack(side=tk.LEFT)

    def _build_datasets_tab(self) -> None:
        frame = self.datasets_tab

        title = ttk.Label(
            frame,
            text="Datasets מומלצים ל-Road Segmentation",
            font=("Segoe UI", 12, "bold"),
        )
        title.pack(anchor="w", padx=10, pady=(10, 8))

        help_text = (
            "1) Massachusetts Roads - יציב, קטן יחסית, מעולה להתחלה.\n"
            "2) SpaceNet - גדול ומגוון, טוב לשיפור מודל לפרודקשן.\n"
            "\n"
            "לחץ Open כדי לפתוח את דף ההורדה/המסמכים."
        )
        ttk.Label(frame, text=help_text, justify=tk.LEFT).pack(anchor="w", padx=10, pady=(0, 8))

        for name, url, description in DATASET_LINKS:
            card = ttk.Frame(frame)
            card.pack(fill=tk.X, padx=10, pady=6)

            ttk.Label(card, text=name, font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
            ttk.Label(card, text=description).grid(row=1, column=0, sticky="w", pady=(2, 0))
            ttk.Button(card, text="Open", command=lambda u=url: webbrowser.open(u)).grid(row=0, column=1, rowspan=2, padx=10)

    def _add_labeled_entry(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.StringVar,
        row: int,
        *,
        select_dir: bool = False,
        open_file: bool = False,
        save_file: bool = False,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=8)
        entry = ttk.Entry(parent, textvariable=variable, width=90)
        entry.grid(row=row, column=1, sticky="we", padx=10, pady=8)

        if select_dir:
            ttk.Button(parent, text="Browse", command=lambda: self._choose_dir(variable)).grid(row=row, column=2, padx=10, pady=8)
        elif open_file:
            ttk.Button(parent, text="Browse", command=lambda: self._choose_file(variable)).grid(row=row, column=2, padx=10, pady=8)
        elif save_file:
            ttk.Button(parent, text="Browse", command=lambda: self._save_file(variable)).grid(row=row, column=2, padx=10, pady=8)

        parent.grid_columnconfigure(1, weight=1)

    def _choose_dir(self, variable: tk.StringVar) -> None:
        selected = filedialog.askdirectory(initialdir=self.project_root)
        if selected:
            variable.set(selected)
            self._auto_recommend_for_variable(variable)

    def _choose_file(self, variable: tk.StringVar) -> None:
        selected = filedialog.askopenfilename(initialdir=self.project_root)
        if selected:
            variable.set(selected)
            self._auto_recommend_for_variable(variable)

    def _save_file(self, variable: tk.StringVar) -> None:
        selected = filedialog.asksaveasfilename(initialdir=self.project_root, defaultextension=".tif")
        if selected:
            variable.set(selected)

    def _auto_recommend_for_variable(self, variable: tk.StringVar) -> None:
        try:
            if variable is self.prep_ortho:
                self._recommend_prepare_params(Path(self.prep_ortho.get()))
            elif variable is self.prep_shapefile:
                self.log("Shapefile selected. You can run Prepare Data directly, or adjust recommended values.")
            elif variable is self.train_images_dir or variable is self.train_masks_dir:
                self._recommend_train_params(Path(self.train_images_dir.get()), Path(self.train_masks_dir.get()))
            elif variable is self.pred_input:
                self._recommend_predict_params(Path(self.pred_input.get()))
            elif variable is self.pred_checkpoint:
                self._recommend_predict_from_checkpoint(Path(self.pred_checkpoint.get()))
        except Exception as exc:
            self.log(f"Auto-recommendation warning: {exc}")

    def _recommend_prepare_params(self, ortho_path: Path) -> None:
        if not ortho_path.exists():
            return

        with rasterio.open(ortho_path) as src:
            width, height = src.width, src.height

        min_dim = min(width, height)
        if min_dim >= 4096:
            tile_size, overlap = 1024, 128
        elif min_dim >= 2048:
            tile_size, overlap = 768, 96
        elif min_dim >= 1024:
            tile_size, overlap = 512, 64
        else:
            tile_size, overlap = 256, 32

        self.prep_tile_size.set(str(tile_size))
        self.prep_overlap.set(str(overlap))
        self.prep_buffer.set("2.0")
        self.prep_min_pixels.set("10")
        self.prep_empty_frac.set("0.2")
        self.prep_workers.set(str(max(1, min(8, (os.cpu_count() or 4) - 1))))

        self.log(
            f"Prepare recommended from orthophoto ({width}x{height}): "
            f"tile={tile_size}, overlap={overlap}, buffer=2.0"
        )

    def _count_image_files(self, folder: Path) -> list[Path]:
        if not folder.exists():
            return []
        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        return sorted([f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts])

    def _recommend_train_params(self, images_dir: Path, masks_dir: Path) -> None:
        if not images_dir.exists() or not masks_dir.exists():
            return

        image_files = self._count_image_files(images_dir)
        mask_files = self._count_image_files(masks_dir)
        if not image_files or not mask_files:
            return

        image_stems = {f.stem for f in image_files}
        mask_stems = {f.stem for f in mask_files}
        paired = len(image_stems.intersection(mask_stems))
        if paired == 0:
            self.log("Train recommendation skipped: no matching image/mask filename stems.")
            return

        has_cuda = torch.cuda.is_available()
        self.train_workers.set(str(max(0, min(8, (os.cpu_count() or 4) - 1))))
        if paired < 40:
            self.train_model.set("unet")
            self.train_batch.set("2" if has_cuda else "1")
            self.train_epochs.set("40")
            self.train_lr.set("0.001")
            self.train_pretrained.set(False)
            self.train_freeze_epochs.set("0")
        elif paired < 200:
            self.train_model.set("deeplabv3_resnet50")
            self.train_batch.set("4" if has_cuda else "2")
            self.train_epochs.set("30")
            self.train_lr.set("0.0003")
            self.train_pretrained.set(True)
            self.train_freeze_epochs.set("3")
        else:
            self.train_model.set("deeplabv3_resnet101")
            self.train_batch.set("8" if has_cuda else "4")
            self.train_epochs.set("25")
            self.train_lr.set("0.0001")
            self.train_pretrained.set(True)
            self.train_freeze_epochs.set("2")

        self.log(
            f"Train recommended from dataset: paired={paired}, model={self.train_model.get()}, "
            f"batch={self.train_batch.get()}, epochs={self.train_epochs.get()}, lr={self.train_lr.get()}"
        )

    def _recommend_predict_params(self, input_path: Path) -> None:
        if not input_path.exists():
            return

        try:
            with rasterio.open(input_path) as src:
                width, height = src.width, src.height
        except Exception:
            return

        max_dim = max(width, height)
        if max_dim >= 8000:
            tile_size, overlap = 1024, 128
        elif max_dim >= 3000:
            tile_size, overlap = 768, 96
        else:
            tile_size, overlap = 512, 64

        self.pred_tile.set(str(tile_size))
        self.pred_overlap.set(str(overlap))
        self.pred_threads.set(str(max(1, min(8, os.cpu_count() or 4))))
        self.pred_threshold.set("0.5")

        default_output = self.project_root / "outputs" / f"{input_path.stem}_road_mask.tif"
        self.pred_output.set(str(default_output))

        self.log(
            f"Predict recommended from input ({width}x{height}): tile={tile_size}, "
            f"overlap={overlap}, threshold=0.5"
        )

    def _recommend_predict_from_checkpoint(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            return
        try:
            state = torch.load(checkpoint_path, map_location="cpu")
            model_name = state.get("model_name") if isinstance(state, dict) else None
            if model_name in {"unet", "deeplabv3_resnet50"}:
                self.pred_model.set(model_name)
                self.log(f"Predict model auto-selected from checkpoint: {model_name}")
        except Exception as exc:
            self.log(f"Checkpoint inspection warning: {exc}")

    def _optimal_thread_settings(self) -> tuple[int, int, int]:
        cpu_total = max(2, os.cpu_count() or 4)
        prep_workers = max(1, min(16, cpu_total - 1))
        train_workers = max(0, min(12, cpu_total - 1))
        pred_threads = max(1, min(16, cpu_total))
        return prep_workers, train_workers, pred_threads

    def apply_max_threads(self) -> None:
        prep_workers, train_workers, pred_threads = self._optimal_thread_settings()
        self.prep_workers.set(str(prep_workers))
        self.train_workers.set(str(train_workers))
        self.pred_threads.set(str(pred_threads))
        self.log(
            f"Applied optimal threading: prepare_workers={prep_workers}, "
            f"train_workers={train_workers}, predict_threads={pred_threads}"
        )

    def _on_prepare_success(self) -> None:
        output_dir = Path(self.prep_output_dir.get())
        train_images_dir = output_dir / "images"
        train_masks_dir = output_dir / "masks"
        self.train_images_dir.set(str(train_images_dir))
        self.train_masks_dir.set(str(train_masks_dir))
        self._recommend_train_params(train_images_dir, train_masks_dir)
        self.log("Prepare completed: Train inputs auto-updated from prepare output.")

    def _on_train_success(self) -> None:
        checkpoint_path = Path(self.train_output.get())
        self.pred_checkpoint.set(str(checkpoint_path))
        self._recommend_predict_from_checkpoint(checkpoint_path)

        pred_input = Path(self.pred_input.get())
        if pred_input.exists():
            output_name = f"{pred_input.stem}_{checkpoint_path.stem}_mask.tif"
        else:
            output_name = f"{checkpoint_path.stem}_road_mask.tif"
        self.pred_output.set(str(self.project_root / "outputs" / output_name))

        self.log("Training completed: Predict checkpoint/output auto-updated.")

    def log(self, message: str) -> None:
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.update_idletasks()
        
        # Also write to log file
        if hasattr(self, 'log_file') and self.log_file and not self.log_file.closed:
            self.log_file.write(message + "\n")
            self.log_file.flush()  # Ensure it's written immediately

    def _run_command_async(self, command: list[str], on_success: callable | None = None) -> None:
        if self.current_process is not None and self.current_process.poll() is None:
            messagebox.showwarning("Busy", "A process is already running. Stop it first.")
            return

        self.log(f"> {' '.join(command)}")

        def target() -> None:
            try:
                self.current_process = subprocess.Popen(
                    command,
                    cwd=self.project_root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

                assert self.current_process.stdout is not None
                for line in self.current_process.stdout:
                    self.log(line.rstrip("\n"))

                return_code = self.current_process.wait()
                if return_code == 0:
                    self.log("Process completed successfully.")
                    if on_success is not None:
                        self.after(0, on_success)
                else:
                    self.log(f"Process failed with exit code {return_code}.")
            except Exception as exc:
                self.log(f"Error: {exc}")
            finally:
                self.current_process = None

        threading.Thread(target=target, daemon=True).start()

    def start_training(self) -> None:
        command = [
            get_python_executable(),
            "train.py",
            "--images-dir",
            self.train_images_dir.get(),
            "--masks-dir",
            self.train_masks_dir.get(),
            "--epochs",
            self.train_epochs.get(),
            "--batch-size",
            self.train_batch.get(),
            "--num-workers",
            self.train_workers.get(),
            "--lr",
            self.train_lr.get(),
            "--model",
            self.train_model.get(),
            "--freeze-backbone-epochs",
            self.train_freeze_epochs.get(),
            "--output",
            self.train_output.get(),
        ]
        if self.train_init_checkpoint.get().strip():
            command.extend(["--init-checkpoint", self.train_init_checkpoint.get().strip()])
        if self.train_pretrained.get():
            command.append("--pretrained-backbone")
        self._run_command_async(command, on_success=self._on_train_success)

    def start_prediction(self) -> None:
        command = [
            get_python_executable(),
            "predict.py",
            "--input",
            self.pred_input.get(),
            "--checkpoint",
            self.pred_checkpoint.get(),
            "--output",
            self.pred_output.get(),
            "--tile-size",
            self.pred_tile.get(),
            "--overlap",
            self.pred_overlap.get(),
            "--num-threads",
            self.pred_threads.get(),
            "--threshold",
            self.pred_threshold.get(),
            "--model",
            self.pred_model.get(),
        ]
        self._run_command_async(command)

    def start_prepare_data(self) -> None:
        command = [
            get_python_executable(),
            "prepare_data.py",
            "--ortho",
            self.prep_ortho.get(),
            "--shapefile",
            self.prep_shapefile.get(),
            "--output-dir",
            self.prep_output_dir.get(),
            "--tile-size",
            self.prep_tile_size.get(),
            "--overlap",
            self.prep_overlap.get(),
            "--buffer",
            self.prep_buffer.get(),
            "--buffer-mode",
            self.prep_buffer_mode.get(),
            "--min-road-pixels",
            self.prep_min_pixels.get(),
            "--include-empty",
            self.prep_empty_frac.get(),
            "--workers",
            self.prep_workers.get(),
        ]
        self._run_command_async(command, on_success=self._on_prepare_success)

    def stop_current_process(self) -> None:
        if self.current_process is None or self.current_process.poll() is not None:
            self.log("No active process to stop.")
            return

        self.current_process.terminate()
        self.log("Stop signal sent.")
    
    def _on_closing(self) -> None:
        """Handle window close event - cleanup resources."""
        if self.current_process is not None and self.current_process.poll() is None:
            self.current_process.terminate()
        
        if hasattr(self, 'log_file') and self.log_file and not self.log_file.closed:
            self.log_file.write("\n=== App Closed ===\n")
            self.log_file.close()
        
        self.destroy()


if __name__ == "__main__":
    app = RoadApp()
    app.mainloop()
