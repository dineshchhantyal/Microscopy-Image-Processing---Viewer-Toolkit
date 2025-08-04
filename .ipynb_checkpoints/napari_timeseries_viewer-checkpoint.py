import sys
import re
from pathlib import Path
import napari
import numpy as np
import dask
import dask.array as da
import tifffile
import imageio
from dask import delayed
from scipy.ndimage import rotate
from skimage.exposure import rescale_intensity
from skimage.color import label2rgb
from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QLabel,
    QSpinBox,
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QListWidget,
    QSplitter,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsRectItem,
    QGraphicsPixmapItem,
    QTabWidget,
    QComboBox,
    QProgressBar,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QPen, QBrush, QColor

# --- File Handling and Data Loading ---


def get_timestamp_from_filename(filename):
    """Extracts the numerical timestamp from a filename."""
    match = re.findall(r"(\d+)", Path(filename).name)
    return int(match[-1]) if match else -1


def sorted_file_list(directory, prefix):
    """Returns a sorted list of TIF files matching the given prefix."""
    files = sorted(
        Path(directory).glob(f"{prefix}_*.tif"),
        key=get_timestamp_from_filename,
    )
    return [str(f) for f in files]


def load_stack_dask(file_list):
    """
    Loads a list of TIF files into a single Dask array (lazy loading).
    """
    if not file_list:
        return None
    with tifffile.TiffFile(file_list[0]) as tif:
        shape = tif.series[0].shape
        dtype = tif.series[0].dtype

    lazy_reader = delayed(tifffile.imread)
    lazy_arrays = [lazy_reader(f) for f in file_list]
    dask_arrays = [
        da.from_delayed(lazy_array, shape=shape, dtype=dtype)
        for lazy_array in lazy_arrays
    ]
    return da.stack(dask_arrays, axis=0)


# --- Frame Processing Logic ---


def add_text_overlay(frame, text_lines, position="top-left", font_size=16):
    """
    Add text overlay to a frame using PIL.

    Args:
        frame: numpy array representing the image (H, W, C)
        text_lines: list of strings to display
        position: "top-left", "top-right", "bottom-left", "bottom-right"
        font_size: size of the font
    """
    if len(text_lines) == 0:
        return frame

    # Convert numpy array to PIL Image
    pil_image = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_image)

    # Try to use a better font, fall back to default if not available
    try:
        # Try to load a system font
        font = ImageFont.truetype("Arial.ttf", font_size)
    except (OSError, IOError):
        try:
            # Try another common font
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
        except (OSError, IOError):
            try:
                # Try Helvetica on macOS
                font = ImageFont.truetype(
                    "/System/Library/Fonts/Helvetica.ttc", font_size
                )
            except (OSError, IOError):
                # Fall back to default font
                font = ImageFont.load_default()

    # Get image dimensions
    width, height = pil_image.size

    # Calculate text positions
    line_height = font_size + 4  # Add some padding between lines

    # Calculate bounding boxes for all text to determine positioning
    text_bboxes = []
    for text in text_lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        text_bboxes.append((text_width, text_height))

    max_width = max(bbox[0] for bbox in text_bboxes) if text_bboxes else 0
    total_height = len(text_lines) * line_height

    # Determine starting position
    margin = 10
    if position == "top-left":
        start_x, start_y = margin, margin
    elif position == "top-right":
        start_x, start_y = width - max_width - margin, margin
    elif position == "bottom-left":
        start_x, start_y = margin, height - total_height - margin
    else:  # bottom-right
        start_x, start_y = width - max_width - margin, height - total_height - margin

    # Draw each line of text with shadow effect
    for i, text in enumerate(text_lines):
        y_pos = start_y + i * line_height

        # Draw shadow (offset by 1 pixel)
        draw.text((start_x + 1, y_pos + 1), text, font=font, fill=(0, 0, 0))
        # Draw main text
        draw.text((start_x, y_pos), text, font=font, fill=(255, 255, 255))

    # Convert back to numpy array
    return np.array(pil_image)


def process_frame(intensity_file, mask_file, options):
    """
    Loads and processes a single time point with rotation and cropping.
    Returns a dictionary with processed frames for each visualization type.
    """
    import time

    start_time = time.time()

    frame_number = options.get("frame_number", 0)
    total_frames = options.get("total_frames", 1)
    print(
        f"[process_frame] Processing frame {frame_number + 1}/{total_frames}: {Path(intensity_file).name}"
    )

    # Time file loading
    load_start = time.time()
    try:
        intensity_t = tifffile.imread(intensity_file)
        mask_t = tifffile.imread(mask_file)
        load_time = time.time() - load_start
        print(
            f"[process_frame] Loaded images in {load_time:.2f}s - intensity: {intensity_t.shape}, mask: {mask_t.shape}"
        )
    except Exception as e:
        print(f"[process_frame] ERROR loading files: {e}")
        raise

    vis_types = options.get("vis_types", ["MIP"])
    results = {}

    # Extract frame information for overlay
    timestamp = get_timestamp_from_filename(intensity_file)

    # Prepare text overlay if enabled
    add_overlay = options.get("add_frame_info", True)
    overlay_text = []
    if add_overlay:
        overlay_text = [
            f"Frame: {frame_number + 1}/{total_frames}",
            f"Timestamp: {timestamp}",
        ]

    for vis_type in vis_types:
        processing_start = time.time()
        print(
            f"[process_frame] Starting {vis_type} processing for frame {frame_number + 1}"
        )

        if vis_type == "MIP":
            mip_start = time.time()
            intensity_view = np.max(intensity_t, axis=0)
            mask_view = np.max(mask_t, axis=0)
            mip_time = time.time() - mip_start
            print(f"[process_frame] MIP calculation took {mip_time:.2f}s")
        else:  # Z-Slice
            z = options["z_slice"]
            intensity_view = (
                intensity_t[z]
                if z < intensity_t.shape[0]
                else np.zeros_like(intensity_t[0])
            )
            mask_view = mask_t[z] if z < mask_t.shape[0] else np.zeros_like(mask_t[0])

        # --- Apply Rotation ---
        angle = options.get("angle", 0)
        if angle != 0:
            intensity_view = rotate(
                intensity_view, angle, reshape=False, mode="constant", cval=0, order=1
            )
            mask_view = rotate(
                mask_view, angle, reshape=False, mode="constant", cval=0, order=0
            )

        # --- Apply Cropping ---
        crop = options.get("crop")
        if crop:
            x, y, w, h = crop
            if w > 0 and h > 0:
                intensity_view = intensity_view[y : y + h, x : x + w]
                mask_view = mask_view[y : y + h, x : x + w]

        vmin, vmax = np.percentile(
            intensity_view, (options["contrast_min"], options["contrast_max"])
        )
        intensity_view = rescale_intensity(
            intensity_view, in_range=(vmin, vmax), out_range=np.uint8
        )
        intensity_frame = np.stack([intensity_view] * 3, axis=-1)

        label_rgb = label2rgb(
            mask_view,
            bg_label=0,
            image=intensity_frame,
            image_alpha=1,
            alpha=options["alpha"],
        )
        label_frame = (label_rgb * 255).astype(np.uint8)

        # Combine intensity and label frames
        combined_frame = np.hstack([intensity_frame, label_frame])

        # Add text overlay if enabled
        if add_overlay and overlay_text:
            overlay_start = time.time()
            # Add Z-slice info for Z-slice visualization
            current_overlay = overlay_text.copy()
            if vis_type == "Z-Slice":
                current_overlay.append(f"Z-slice: {options['z_slice']}")

            combined_frame = add_text_overlay(
                combined_frame,
                current_overlay,
                position="top-left",
                font_size=14,
            )
            overlay_time = time.time() - overlay_start
            print(f"[process_frame] Text overlay took {overlay_time:.2f}s")

        results[vis_type] = combined_frame
        processing_time = time.time() - processing_start
        print(
            f"[process_frame] {vis_type} processing completed in {processing_time:.2f}s"
        )

    total_time = time.time() - start_time
    print(
        f"[process_frame] Completed frame {frame_number + 1}/{total_frames} with {len(results)} visualization types in {total_time:.2f}s"
    )

    # For backward compatibility, return single frame if only one type
    if len(results) == 1:
        return list(results.values())[0]
    return results


# --- Worker Threads ---


class VideoWorker(QThread):
    status_update = pyqtSignal(str)
    finished = pyqtSignal(str)
    task_finished = pyqtSignal()

    def __init__(self, intensity_files, mask_files, options):
        super().__init__()
        self.intensity_files = intensity_files
        self.mask_files = mask_files
        self.options = options
        self.is_cancelled = False

    def run(self):
        try:
            from datetime import datetime

            vis_types = self.options.get("vis_types", [])
            if not vis_types:
                print("[VideoWorker] No visualization types selected, exiting")
                return

            print(f"[VideoWorker] Starting video generation")
            print(f"[VideoWorker] Files to process: {len(self.intensity_files)}")
            print(f"[VideoWorker] Visualization types: {vis_types}")
            print(
                f"[VideoWorker] Options: FPS={self.options.get('fps', 10)}, Quality={self.options.get('quality', 23)}"
            )
            if self.options.get("crop"):
                print(f"[VideoWorker] Cropping enabled: {self.options['crop']}")
            if self.options.get("angle", 0) != 0:
                print(
                    f"[VideoWorker] Rotation enabled: {self.options['angle']} degrees"
                )

            # Process all frames once for all visualization types
            self.status_update.emit("Processing frames for all visualization types...")
            print(
                f"[VideoWorker] Creating {len(self.intensity_files)} delayed frame processing tasks"
            )

            # Create processing tasks with frame information
            lazy_frames = []
            for i in range(len(self.intensity_files)):
                # Add frame information to options for each frame
                frame_options = self.options.copy()
                frame_options["frame_number"] = i
                frame_options["total_frames"] = len(self.intensity_files)

                lazy_frames.append(
                    delayed(process_frame)(
                        self.intensity_files[i], self.mask_files[i], frame_options
                    )
                )

            print(f"[VideoWorker] Created {len(lazy_frames)} lazy frame tasks")

            # Compute all frames
            self.status_update.emit("Computing frames...")
            print(f"[VideoWorker] Starting computation of {len(lazy_frames)} frames...")

            try:
                # For large datasets, reduce parallelism to avoid I/O bottlenecks
                if len(lazy_frames) > 50:
                    print(
                        f"[VideoWorker] Large dataset detected ({len(lazy_frames)} frames), using reduced parallelism"
                    )

                    with dask.config.set(
                        num_workers=4
                    ):  # Limit to 4 workers for I/O-bound tasks
                        all_frames = dask.compute(*lazy_frames, scheduler="threads")
                else:
                    print(
                        f"[VideoWorker] Using dask threads scheduler for parallel processing"
                    )
                    all_frames = dask.compute(*lazy_frames, scheduler="threads")

                print(
                    f"[VideoWorker] Successfully computed all {len(all_frames)} frames"
                )
            except Exception as e:
                print(f"[VideoWorker] ERROR during frame computation: {e}")
                self.finished.emit(f"Error computing frames: {e}")
                return

            # Create separate videos for each visualization type
            quality = self.options.get("quality", 23)
            ffmpeg_params = ["-crf", str(quality)]
            print(
                f"[VideoWorker] Starting video creation for {len(vis_types)} visualization types"
            )
            print(f"[VideoWorker] Video quality setting: CRF {quality}")

            for vis_type in vis_types:
                if self.is_cancelled:
                    print(f"[VideoWorker] Video generation cancelled before {vis_type}")
                    break

                print(f"[VideoWorker] Creating {vis_type} video...")

                # Create descriptive filename with parameters
                start_ts = min(
                    [get_timestamp_from_filename(f) for f in self.intensity_files]
                )
                end_ts = max(
                    [get_timestamp_from_filename(f) for f in self.intensity_files]
                )
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                # Build filename components
                output_prefix = self.options.get("output_prefix", "timeseries")
                filename_parts = [
                    f"{output_prefix}_{vis_type.lower().replace('-', '_')}",
                    f"ts{start_ts}-{end_ts}",
                    f"frames{len(self.intensity_files)}",
                    f"fps{self.options['fps']}",
                    timestamp,
                ]

                # Add optional parameters if they're being used
                if self.options.get("angle", 0) != 0:
                    filename_parts.append(f"rot{self.options['angle']}")

                if self.options.get("crop"):
                    x, y, w, h = self.options["crop"]
                    filename_parts.append(f"crop{x}x{y}_{w}x{h}")

                if vis_type == "Z-Slice":
                    filename_parts.append(f"z{self.options['z_slice']}")

                output_path = "_".join(filename_parts) + ".mp4"
                self.status_update.emit(f"Writing {vis_type} video to {output_path}...")
                print(f"[VideoWorker] Output file: {output_path}")
                print(f"[VideoWorker] Full path: {Path(output_path).absolute()}")
                print(
                    f"[VideoWorker] Writing {len(all_frames)} frames at {self.options['fps']} FPS"
                )

                with imageio.get_writer(
                    output_path, fps=self.options["fps"], ffmpeg_params=ffmpeg_params
                ) as writer:
                    print(f"[VideoWorker] Video writer initialized for {vis_type}")

                    for i, frame_data in enumerate(all_frames):
                        if self.is_cancelled:
                            print(f"[VideoWorker] Cancelled during frame {i+1}")
                            break

                        # Handle both single frame and multi-frame results
                        if isinstance(frame_data, dict):
                            frame = frame_data[vis_type]
                        else:
                            frame = frame_data  # Single type processing

                        writer.append_data(frame)

                        # Update progress less frequently to avoid resource issues
                        if i % 10 == 0 or i == len(all_frames) - 1:
                            self.status_update.emit(
                                f"Writing {vis_type} video: {i+1}/{len(all_frames)}"
                            )

                if not self.is_cancelled:
                    self.status_update.emit(f"Finished {vis_type} video.")

            self.finished.emit(
                "Video generation cancelled."
                if self.is_cancelled
                else "All video tasks complete."
            )
        except Exception as e:
            self.finished.emit(f"Error: {e}")
        finally:
            self.task_finished.emit()

    def stop(self):
        self.is_cancelled = True
        # Give the thread a moment to respond to cancellation
        if self.isRunning():
            self.wait(1000)  # Wait up to 1 second for graceful shutdown


class PreviewWorker(QThread):
    result_ready = pyqtSignal(object)  # Changed to object to handle dict or array
    error = pyqtSignal(str)

    def __init__(self, intensity_file, mask_file, options):
        super().__init__()
        self.intensity_file = intensity_file
        self.mask_file = mask_file
        self.options = options

    def run(self):
        try:
            preview_options = self.options.copy()
            # Always disable crop and angle for preview to show full image
            preview_options["crop"] = None
            preview_options["angle"] = 0
            frame_data = process_frame(
                self.intensity_file, self.mask_file, preview_options
            )
            self.result_ready.emit(frame_data)
        except FileNotFoundError as e:
            self.error.emit(f"File not found: {e.filename}")
        except Exception as e:
            self.error.emit(f"An error occurred: {e}")


class NapariWorker(QThread):
    data_ready = pyqtSignal(object, object)
    finished = pyqtSignal()
    status_update = pyqtSignal(str)

    def __init__(self, intensity_files, mask_files):
        super().__init__()
        self.intensity_files = intensity_files
        self.mask_files = mask_files

    def run(self):
        try:
            self.status_update.emit("Loading data for Napari...")
            intensity_stack = load_stack_dask(self.intensity_files)
            mask_stack = load_stack_dask(self.mask_files)
            self.data_ready.emit(intensity_stack, mask_stack)
        except Exception as e:
            print(f"Error loading data for Napari: {e}")
            self.data_ready.emit(None, None)  # Emit null data on error
        finally:
            self.finished.emit()


# --- Main GUI Application ---


class LauncherApp(QMainWindow):
    def __init__(self, intensity_folder, label_folder):
        super().__init__()
        self.setWindowTitle("Data Launcher & Pre-Visualizer")
        self.setGeometry(100, 100, 1200, 700)

        self.intensity_folder = Path(intensity_folder)
        self.label_folder = Path(label_folder)
        self.all_intensity_files = sorted_file_list(intensity_folder, "nuclei_reg8")

        if not self.all_intensity_files:
            raise FileNotFoundError("Could not find intensity files.")

        self.timestamps = [
            get_timestamp_from_filename(f) for f in self.all_intensity_files
        ]
        self.min_ts, self.max_ts = min(self.timestamps), max(self.timestamps)

        self.video_worker = None
        self.preview_worker = None
        self.napari_worker = None
        self._init_ui()

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        controls_group = self._create_controls_group()
        napari_group = self._create_napari_launcher_group()
        left_layout.addWidget(controls_group)
        left_layout.addWidget(napari_group)
        left_layout.addStretch()

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        preview_group = self._create_preview_group()
        right_layout.addWidget(preview_group)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([450, 750])
        main_layout.addWidget(splitter)

    def _create_controls_group(self):
        group = QGroupBox("Controls")
        layout = QFormLayout()

        vis_type_layout = QHBoxLayout()
        self.mip_checkbox = QCheckBox("MIP")
        self.mip_checkbox.setChecked(True)
        self.zslice_checkbox = QCheckBox("Z-Slice")
        self.zslice_checkbox.stateChanged.connect(self._toggle_z_slice)
        vis_type_layout.addWidget(self.mip_checkbox)
        vis_type_layout.addWidget(self.zslice_checkbox)
        layout.addRow("Visualization Types:", vis_type_layout)

        # Z-slice controls with common presets
        z_slice_layout = QVBoxLayout()

        # Common Z-slice presets
        preset_layout = QHBoxLayout()
        self.z_preset_combo = QComboBox()
        self.z_preset_combo.addItems(
            ["Custom", "Bottom (0%)", "25%", "Mid (50%)", "75%", "Top (100%)"]
        )
        self.z_preset_combo.setCurrentText("Mid (50%)")
        self.z_preset_combo.currentTextChanged.connect(self._on_z_preset_changed)
        preset_layout.addWidget(QLabel("Preset:"))
        preset_layout.addWidget(self.z_preset_combo)
        z_slice_layout.addLayout(preset_layout)

        # Manual Z-slice spinbox
        manual_layout = QHBoxLayout()
        self.z_slice_spinbox = QSpinBox()
        with tifffile.TiffFile(self.all_intensity_files[0]) as tif:
            self.max_z = tif.series[0].shape[0] - 1
            self.z_slice_spinbox.setRange(0, self.max_z)
        self.z_slice_spinbox.setValue(self.max_z // 2)  # Start at middle
        self.z_slice_spinbox.valueChanged.connect(self._on_manual_z_changed)
        manual_layout.addWidget(QLabel("Manual:"))
        manual_layout.addWidget(self.z_slice_spinbox)
        z_slice_layout.addLayout(manual_layout)

        self.z_slice_label = QLabel("Z-Slice:")
        layout.addRow(self.z_slice_label, z_slice_layout)
        self._toggle_z_slice()

        ts_layout = QHBoxLayout()
        self.start_ts_spinbox = QSpinBox()
        ts_layout.addWidget(self.start_ts_spinbox)
        self.end_ts_spinbox = QSpinBox()
        ts_layout.addWidget(self.end_ts_spinbox)
        for spinbox in [self.start_ts_spinbox, self.end_ts_spinbox]:
            spinbox.setRange(self.min_ts, self.max_ts)
        self.start_ts_spinbox.setValue(self.min_ts)
        self.end_ts_spinbox.setValue(self.max_ts)
        layout.addRow("Timestamp Range:", ts_layout)

        self.angle_slider = QSlider(Qt.Orientation.Horizontal)
        self.angle_slider.setRange(-45, 45)
        self.angle_slider.setValue(0)
        self.angle_slider.valueChanged.connect(self.update_crop_box_transform)
        layout.addRow("Rotation Angle:", self.angle_slider)

        # Crop enable/disable checkbox
        self.crop_enabled_checkbox = QCheckBox("Enable Cropping")
        self.crop_enabled_checkbox.setChecked(False)
        self.crop_enabled_checkbox.stateChanged.connect(self._toggle_crop_controls)
        layout.addRow("Cropping:", self.crop_enabled_checkbox)

        crop_layout = QHBoxLayout()
        self.crop_x = QSpinBox()
        self.crop_y = QSpinBox()
        self.crop_w = QSpinBox()
        self.crop_h = QSpinBox()
        for spinbox in [self.crop_x, self.crop_y, self.crop_w, self.crop_h]:
            spinbox.setRange(0, 4096)
            crop_layout.addWidget(spinbox)
            spinbox.valueChanged.connect(self.update_crop_box_from_spinbox)
        self.crop_layout_label = QLabel("Crop (X,Y,W,H):")
        layout.addRow(self.crop_layout_label, crop_layout)

        # Store crop spinboxes for easy access
        self.crop_spinboxes = [self.crop_x, self.crop_y, self.crop_w, self.crop_h]
        self._toggle_crop_controls()  # Initialize state

        self.fps_spinbox = QSpinBox()
        self.fps_spinbox.setRange(1, 60)
        self.fps_spinbox.setValue(10)
        layout.addRow("Video FPS:", self.fps_spinbox)

        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(18, 30)
        self.quality_slider.setValue(23)
        self.quality_slider.setInvertedAppearance(True)
        layout.addRow("Quality (Low <-> High):", self.quality_slider)

        # Frame info overlay checkbox
        self.frame_info_checkbox = QCheckBox("Show Frame Info")
        self.frame_info_checkbox.setChecked(True)
        layout.addRow("Video Overlay:", self.frame_info_checkbox)

        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(40)
        layout.addRow("Label Alpha:", self.alpha_slider)
        self.contrast_min_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_min_slider.setRange(0, 99)
        self.contrast_min_slider.setValue(1)
        layout.addRow("Contrast Min %:", self.contrast_min_slider)
        self.contrast_max_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_max_slider.setRange(1, 100)
        self.contrast_max_slider.setValue(99)
        layout.addRow("Contrast Max %:", self.contrast_max_slider)

        self.generate_button = QPushButton("Generate Video(s)")
        self.generate_button.clicked.connect(self.start_video_generation)
        layout.addRow(self.generate_button)

        # Progress bar for video generation
        self.video_progress_bar = QProgressBar()
        self.video_progress_bar.setVisible(False)
        layout.addRow("Progress:", self.video_progress_bar)

        self.status_label = QLabel("Ready")
        layout.addRow("Status:", self.status_label)

        group.setLayout(layout)
        return group

    def _create_napari_launcher_group(self):
        group = QGroupBox("Full Interactive Viewer")
        layout = QVBoxLayout()
        self.launch_button = QPushButton("Launch Full Viewer")
        self.launch_button.clicked.connect(self.launch_napari)
        layout.addWidget(self.launch_button)
        group.setLayout(layout)
        return group

    def _create_preview_group(self):
        group = QGroupBox("Enhanced File Preview")
        layout = QVBoxLayout()

        # File selection and controls
        file_controls = QHBoxLayout()

        self.file_list_widget = QListWidget()
        for f in self.all_intensity_files:
            self.file_list_widget.addItem(Path(f).name)
        file_controls.addWidget(self.file_list_widget, 2)

        # File navigation controls
        nav_layout = QVBoxLayout()
        self.prev_file_btn = QPushButton("← Previous")
        self.next_file_btn = QPushButton("Next →")
        self.auto_preview_checkbox = QCheckBox("Auto Preview")
        self.auto_preview_checkbox.setChecked(False)

        nav_layout.addWidget(self.prev_file_btn)
        nav_layout.addWidget(self.next_file_btn)
        nav_layout.addWidget(self.auto_preview_checkbox)
        nav_layout.addStretch()

        file_controls.addLayout(nav_layout, 1)
        layout.addLayout(file_controls)

        # Preview controls
        preview_controls = QHBoxLayout()
        self.preview_button = QPushButton("Preview Selected File")
        self.preview_button.clicked.connect(self.start_preview)

        self.zoom_combo = QComboBox()
        self.zoom_combo.addItems(
            ["25%", "50%", "75%", "100%", "125%", "150%", "200%", "Fit"]
        )
        self.zoom_combo.setCurrentText("Fit")
        self.zoom_combo.currentTextChanged.connect(self.update_zoom)

        preview_controls.addWidget(self.preview_button)
        preview_controls.addWidget(QLabel("Zoom:"))
        preview_controls.addWidget(self.zoom_combo)
        preview_controls.addStretch()

        # Create a widget for preview controls and add it to the layout
        preview_controls_widget = QWidget()
        preview_controls_widget.setLayout(preview_controls)
        layout.addWidget(preview_controls_widget)

        # Tab widget for different visualization types
        self.preview_tabs = QTabWidget()

        # Initialize preview scenes and views for each tab
        self.preview_data = {}

        # Create tabs dynamically based on available vis types
        for vis_type in ["MIP", "Z-Slice"]:
            tab_widget = QWidget()
            tab_layout = QVBoxLayout(tab_widget)

            scene = QGraphicsScene()
            view = QGraphicsView(scene)
            view.setMinimumSize(400, 300)
            tab_layout.addWidget(view)

            # Create persistent items for each tab
            pixmap_item = QGraphicsPixmapItem()
            crop_box = QGraphicsRectItem()
            crop_box.setPen(QPen(QColor("yellow"), 2, Qt.PenStyle.DashLine))
            crop_box.setBrush(QBrush(QColor(255, 255, 0, 30)))
            crop_box.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable)
            crop_box.setFlag(
                QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges
            )

            scene.addItem(pixmap_item)
            scene.addItem(crop_box)
            crop_box.setVisible(False)

            self.preview_data[vis_type] = {
                "scene": scene,
                "view": view,
                "pixmap_item": pixmap_item,
                "crop_box": crop_box,
            }

            self.preview_tabs.addTab(tab_widget, vis_type)

        layout.addWidget(self.preview_tabs)

        # Preview info panel
        info_layout = QHBoxLayout()
        self.info_label = QLabel("Select a file and click Preview")
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        info_layout.addWidget(self.info_label)
        info_layout.addWidget(self.progress_bar)
        layout.addLayout(info_layout)

        # Connect navigation buttons
        self.prev_file_btn.clicked.connect(self.select_previous_file)
        self.next_file_btn.clicked.connect(self.select_next_file)
        self.file_list_widget.currentRowChanged.connect(self.on_file_selection_changed)

        group.setLayout(layout)
        return group

    def _get_filtered_files(self):
        start_ts = self.start_ts_spinbox.value()
        end_ts = self.end_ts_spinbox.value()

        filtered_intensity_files = [
            f
            for f in self.all_intensity_files
            if start_ts <= get_timestamp_from_filename(f) <= end_ts
        ]

        filtered_mask_files = [
            str(self.label_folder / Path(f).name.replace("nuclei_", "label_"))
            for f in filtered_intensity_files
        ]

        return filtered_intensity_files, filtered_mask_files

    def _get_current_options(self):
        vis_types = []
        if self.mip_checkbox.isChecked():
            vis_types.append("MIP")
        if self.zslice_checkbox.isChecked():
            vis_types.append("Z-Slice")

        # Only include crop if cropping is enabled and has valid dimensions
        crop = None
        if self.crop_enabled_checkbox.isChecked():
            crop_values = (
                self.crop_x.value(),
                self.crop_y.value(),
                self.crop_w.value(),
                self.crop_h.value(),
            )
            # Only use crop if width and height are greater than 0
            if crop_values[2] > 0 and crop_values[3] > 0:
                crop = crop_values

        return {
            "vis_types": vis_types,
            "z_slice": self.z_slice_spinbox.value(),
            "fps": self.fps_spinbox.value(),
            "alpha": self.alpha_slider.value() / 100.0,
            "contrast_min": self.contrast_min_slider.value(),
            "contrast_max": self.contrast_max_slider.value(),
            "angle": self.angle_slider.value(),
            "crop": crop,
            "quality": self.quality_slider.value(),
            "add_frame_info": self.frame_info_checkbox.isChecked(),
        }

    def _toggle_z_slice(self):
        is_enabled = self.zslice_checkbox.isChecked()
        self.z_slice_spinbox.setEnabled(is_enabled)
        self.z_preset_combo.setEnabled(is_enabled)
        self.z_slice_label.setEnabled(is_enabled)

    def _on_z_preset_changed(self, preset_text):
        """Handle Z-slice preset selection"""
        if preset_text == "Custom":
            # Don't change the spinbox value, let user control it
            return
        elif preset_text == "Bottom (0%)":
            z_value = 0
        elif preset_text == "25%":
            z_value = int(self.max_z * 0.25)
        elif preset_text == "Mid (50%)":
            z_value = self.max_z // 2
        elif preset_text == "75%":
            z_value = int(self.max_z * 0.75)
        elif preset_text == "Top (100%)":
            z_value = self.max_z
        else:
            return

        # Update spinbox without triggering its change handler
        self.z_slice_spinbox.blockSignals(True)
        self.z_slice_spinbox.setValue(z_value)
        self.z_slice_spinbox.blockSignals(False)

    def _on_manual_z_changed(self):
        """Handle manual Z-slice spinbox changes"""
        # Set preset to "Custom" when user manually changes the value
        self.z_preset_combo.blockSignals(True)
        self.z_preset_combo.setCurrentText("Custom")
        self.z_preset_combo.blockSignals(False)

    def _toggle_crop_controls(self):
        is_enabled = self.crop_enabled_checkbox.isChecked()
        self.crop_layout_label.setEnabled(is_enabled)
        for spinbox in self.crop_spinboxes:
            spinbox.setEnabled(is_enabled)

        # Update crop box visibility in preview (only if preview_data exists)
        if hasattr(self, "preview_data"):
            for vis_type in self.preview_data:
                self.preview_data[vis_type]["crop_box"].setVisible(is_enabled)

        # If disabling, reset crop values to 0
        if not is_enabled:
            for spinbox in self.crop_spinboxes:
                spinbox.blockSignals(True)
                spinbox.setValue(0)
                spinbox.blockSignals(False)

    def start_video_generation(self):
        if self.video_worker and self.video_worker.isRunning():
            self.video_worker.stop()
            return

        options = self._get_current_options()
        if not options["vis_types"]:
            self.status_label.setText("Error: Select at least one visualization type.")
            return

        intensity_files, mask_files = self._get_filtered_files()
        if not intensity_files:
            self.status_label.setText("Error: No files in selected timestamp range.")
            return

        self.video_worker = VideoWorker(intensity_files, mask_files, options)
        self.video_worker.status_update.connect(self.status_label.setText)
        self.video_worker.finished.connect(self.status_label.setText)
        self.video_worker.task_finished.connect(self.on_video_finished)
        self.video_worker.start()

        self.generate_button.setText("Cancel")
        self.video_progress_bar.setVisible(True)
        self.video_progress_bar.setRange(0, 0)  # Indeterminate progress
        self.status_label.setText("Starting video generation...")

    def on_video_finished(self):
        self.generate_button.setText("Generate Video(s)")
        self.video_progress_bar.setVisible(False)

        # Properly cleanup the video worker
        if self.video_worker:
            self.video_worker.wait()  # Ensure thread has fully stopped
            self.video_worker.deleteLater()  # Schedule for deletion
            self.video_worker = None

    def select_previous_file(self):
        current_row = self.file_list_widget.currentRow()
        if current_row > 0:
            self.file_list_widget.setCurrentRow(current_row - 1)
            if self.auto_preview_checkbox.isChecked():
                self.start_preview()

    def select_next_file(self):
        current_row = self.file_list_widget.currentRow()
        if current_row < self.file_list_widget.count() - 1:
            self.file_list_widget.setCurrentRow(current_row + 1)
            if self.auto_preview_checkbox.isChecked():
                self.start_preview()

    def on_file_selection_changed(self, current_row):
        if current_row >= 0 and self.auto_preview_checkbox.isChecked():
            self.start_preview()

        # Update navigation button states
        self.prev_file_btn.setEnabled(current_row > 0)
        self.next_file_btn.setEnabled(current_row < self.file_list_widget.count() - 1)

    def update_zoom(self, zoom_text):
        current_tab = self.preview_tabs.currentIndex()
        vis_type = ["MIP", "Z-Slice"][current_tab]
        view = self.preview_data[vis_type]["view"]

        if zoom_text == "Fit":
            view.fitInView(
                view.scene().itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio
            )
        else:
            zoom_value = int(zoom_text.replace("%", "")) / 100.0
            view.setTransform(view.transform().scale(zoom_value, zoom_value))

    def start_preview(self):
        if self.preview_worker and self.preview_worker.isRunning():
            return

        current_item = self.file_list_widget.currentItem()
        if not current_item:
            self.info_label.setText("Please select a file to preview.")
            return

        options = self._get_current_options()
        if not options["vis_types"]:
            self.display_error("Select a visualization type (MIP or Z-Slice).")
            return

        self.preview_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress
        self.info_label.setText("Generating preview...")

        intensity_base_name = current_item.text()
        intensity_file = self.intensity_folder / intensity_base_name
        mask_base_name = intensity_base_name.replace("nuclei_", "label_")
        mask_file = self.label_folder / mask_base_name

        self.preview_worker = PreviewWorker(
            str(intensity_file), str(mask_file), options
        )
        self.preview_worker.result_ready.connect(self.display_preview)
        self.preview_worker.error.connect(self.display_error)
        self.preview_worker.finished.connect(self.on_preview_finished)
        self.preview_worker.start()

    def on_preview_finished(self):
        self.preview_button.setEnabled(True)
        self.progress_bar.setVisible(False)

        # Properly cleanup the preview worker
        if self.preview_worker:
            self.preview_worker.wait()  # Ensure thread has fully stopped
            self.preview_worker.deleteLater()  # Schedule for deletion
            self.preview_worker = None

    def display_preview(self, frame_data):
        # Handle both single frame and multi-frame results
        if isinstance(frame_data, dict):
            frames = frame_data
        else:
            # Single frame - assume it's for the first selected vis type
            options = self._get_current_options()
            frames = {options["vis_types"][0]: frame_data}

        for vis_type, frame in frames.items():
            if vis_type not in self.preview_data:
                continue

            h, w, ch = frame.shape
            q_image = QImage(frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)

            preview_items = self.preview_data[vis_type]
            preview_items["pixmap_item"].setPixmap(pixmap)

            # Only show crop box if cropping is enabled
            crop_box_visible = self.crop_enabled_checkbox.isChecked()
            preview_items["crop_box"].setVisible(crop_box_visible)

            # Set initial crop box size for each visualization type (only if cropping is enabled)
            if crop_box_visible:
                self.crop_w.blockSignals(True)
                self.crop_h.blockSignals(True)
                self.crop_x.blockSignals(True)
                self.crop_y.blockSignals(True)

                self.crop_w.setValue(w // 4)
                self.crop_h.setValue(h // 4)
                self.crop_x.setValue((w - self.crop_w.value()) // 2)
                self.crop_y.setValue((h - self.crop_h.value()) // 2)

                self.crop_w.blockSignals(False)
                self.crop_h.blockSignals(False)
                self.crop_x.blockSignals(False)
                self.crop_y.blockSignals(False)

                self.update_crop_box_from_spinbox_for_type(vis_type)
            preview_items["view"].setSceneRect(
                preview_items["scene"].itemsBoundingRect()
            )

        # Update zoom to fit
        self.update_zoom(self.zoom_combo.currentText())

        # Update info
        current_item = self.file_list_widget.currentItem()
        if current_item:
            file_name = current_item.text()
            timestamp = get_timestamp_from_filename(file_name)
            vis_types_str = ", ".join(frames.keys())
            self.info_label.setText(
                f"File: {file_name} | Timestamp: {timestamp} | Types: {vis_types_str}"
            )

    def update_crop_box_from_spinbox_for_type(self, vis_type):
        if vis_type in self.preview_data and self.crop_enabled_checkbox.isChecked():
            crop_box = self.preview_data[vis_type]["crop_box"]
            crop_box.setRect(
                self.crop_x.value(),
                self.crop_y.value(),
                self.crop_w.value(),
                self.crop_h.value(),
            )
            self.update_crop_box_transform_for_type(vis_type)

    def update_crop_box_transform_for_type(self, vis_type):
        if vis_type in self.preview_data and self.crop_enabled_checkbox.isChecked():
            crop_box = self.preview_data[vis_type]["crop_box"]
            rect = crop_box.rect()
            center_x = rect.x() + rect.width() / 2
            center_y = rect.y() + rect.height() / 2
            crop_box.setTransformOriginPoint(center_x, center_y)
            crop_box.setRotation(self.angle_slider.value())

    def update_crop_box_from_spinbox(self):
        # Update crop box for all visualization types (only if cropping is enabled)
        if self.crop_enabled_checkbox.isChecked():
            for vis_type in self.preview_data:
                self.update_crop_box_from_spinbox_for_type(vis_type)

    def update_crop_box_transform(self):
        # Update crop box transform for all visualization types (only if cropping is enabled)
        if self.crop_enabled_checkbox.isChecked():
            for vis_type in self.preview_data:
                self.update_crop_box_transform_for_type(vis_type)

    def display_error(self, message):
        # Clear all preview tabs
        for vis_type in self.preview_data:
            self.preview_data[vis_type]["pixmap_item"].setPixmap(QPixmap())
            self.preview_data[vis_type]["crop_box"].setVisible(False)
        self.info_label.setText(f"Error: {message}")
        self.progress_bar.setVisible(False)

    def launch_napari(self):
        if self.napari_worker and self.napari_worker.isRunning():
            return

        intensity_files, mask_files = self._get_filtered_files()
        if not intensity_files:
            self.status_label.setText("Error: No files in selected timestamp range.")
            return

        self.napari_worker = NapariWorker(intensity_files, mask_files)
        self.napari_worker.status_update.connect(self.status_label.setText)
        self.napari_worker.data_ready.connect(self.on_napari_data_ready)
        self.napari_worker.start()
        self.launch_button.setEnabled(False)
        self.status_label.setText("Loading Napari data in background...")

    def on_napari_data_ready(self, intensity_stack, mask_stack):
        self.status_label.setText("Launching Napari viewer...")

        if intensity_stack is not None and mask_stack is not None:
            self.hide()
            viewer = napari.Viewer(ndisplay=3)
            viewer.add_image(
                intensity_stack, name="Intensity", colormap="gray", rendering="mip"
            )
            viewer.add_labels(mask_stack, name="Segmentation")
            # Use the correct napari event handling
            viewer.window._qt_window.closeEvent = lambda event: self.on_napari_closed(
                event
            )
        else:
            self.status_label.setText("Error: Failed to load data for Napari.")
            self.launch_button.setEnabled(True)

    def on_napari_closed(self, event):
        self.show()
        self.status_label.setText("Napari closed. Ready.")
        self.launch_button.setEnabled(True)

        # Properly cleanup the napari worker
        if self.napari_worker:
            self.napari_worker.wait()  # Ensure thread has fully stopped
            self.napari_worker.deleteLater()  # Schedule for deletion
            self.napari_worker = None

        # Accept the close event
        event.accept()

    def closeEvent(self, event):
        # Properly stop and wait for all worker threads before closing
        if self.video_worker and self.video_worker.isRunning():
            self.video_worker.stop()
            if not self.video_worker.wait(5000):  # Wait up to 5 seconds
                self.video_worker.terminate()
                self.video_worker.wait()

        if self.preview_worker and self.preview_worker.isRunning():
            if not self.preview_worker.wait(2000):  # Wait up to 2 seconds
                self.preview_worker.terminate()
                self.preview_worker.wait()

        if self.napari_worker and self.napari_worker.isRunning():
            if not self.napari_worker.wait(2000):  # Wait up to 2 seconds
                self.napari_worker.terminate()
                self.napari_worker.wait()

        event.accept()


def parse_arguments():
    """Parse command line arguments for the napari timeseries viewer."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Napari Timeseries Viewer - Generate videos from 3D/4D image stacks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch GUI with folders
  python napari_timeseries_viewer.py /path/to/intensity /path/to/labels

  # Generate MIP video with custom settings
  python napari_timeseries_viewer.py /path/to/intensity /path/to/labels --headless --mip --fps 15 --quality 20

  # Generate both MIP and Z-slice videos
  python napari_timeseries_viewer.py /path/to/intensity /path/to/labels --headless --mip --z-slice 25 --fps 10

  # Generate video with cropping and rotation
  python napari_timeseries_viewer.py /path/to/intensity /path/to/labels --headless --mip --crop 100 50 300 200 --angle 15
        """,
    )

    # Required arguments
    parser.add_argument(
        "intensity_folder",
        help="Path to folder containing intensity TIFF files (nuclei_reg8_*.tif)",
    )
    parser.add_argument(
        "label_folder", help="Path to folder containing label TIFF files (label_*.tif)"
    )

    # GUI mode
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (generate videos without GUI)",
    )

    # Visualization types
    parser.add_argument(
        "--mip",
        action="store_true",
        help="Generate Maximum Intensity Projection (MIP) video",
    )
    parser.add_argument(
        "--z-slice",
        type=int,
        metavar="Z",
        help="Generate Z-slice video at specified slice index",
    )

    # Time range
    parser.add_argument(
        "--start-ts",
        type=int,
        metavar="START",
        help="Start timestamp for video generation",
    )
    parser.add_argument(
        "--end-ts", type=int, metavar="END", help="End timestamp for video generation"
    )

    # Video settings
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        metavar="FPS",
        help="Video frame rate (default: 10)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=23,
        metavar="CRF",
        help="Video quality (CRF value, lower=better, default: 23)",
    )

    # Image processing
    parser.add_argument(
        "--angle",
        type=float,
        default=0,
        metavar="DEGREES",
        help="Rotation angle in degrees (default: 0)",
    )
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        help="Crop region: X Y Width Height",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.4,
        metavar="ALPHA",
        help="Label overlay alpha transparency (0-1, default: 0.4)",
    )
    parser.add_argument(
        "--contrast-min",
        type=int,
        default=1,
        metavar="MIN",
        help="Contrast minimum percentile (default: 1)",
    )
    parser.add_argument(
        "--contrast-max",
        type=int,
        default=99,
        metavar="MAX",
        help="Contrast maximum percentile (default: 99)",
    )

    # Frame overlay
    parser.add_argument(
        "--no-frame-info",
        action="store_true",
        help="Disable frame information overlay on videos",
    )

    # Output
    parser.add_argument(
        "--output-prefix",
        type=str,
        metavar="PREFIX",
        help="Prefix for output video files",
    )

    return parser.parse_args()


def run_headless_generation(args):
    """Run video generation in headless mode based on command line arguments."""
    import os

    print(f"[Headless] Starting video generation...")
    print(f"[Headless] Working directory: {os.getcwd()}")
    print(f"[Headless] Intensity folder: {args.intensity_folder}")
    print(f"[Headless] Label folder: {args.label_folder}")

    # Get file lists
    intensity_files = sorted_file_list(args.intensity_folder, "nuclei_reg8")
    if not intensity_files:
        print("ERROR: No intensity files found matching pattern 'nuclei_reg8_*.tif'")
        return 1

    # Filter by timestamp range if specified
    if args.start_ts is not None or args.end_ts is not None:
        timestamps = [get_timestamp_from_filename(f) for f in intensity_files]
        min_ts, max_ts = min(timestamps), max(timestamps)

        start_ts = args.start_ts if args.start_ts is not None else min_ts
        end_ts = args.end_ts if args.end_ts is not None else max_ts

        intensity_files = [
            f
            for f in intensity_files
            if start_ts <= get_timestamp_from_filename(f) <= end_ts
        ]
        print(
            f"[Headless] Filtered to {len(intensity_files)} files (ts: {start_ts}-{end_ts})"
        )

    mask_files = [
        str(Path(args.label_folder) / Path(f).name.replace("nuclei_", "label_"))
        for f in intensity_files
    ]

    # Determine visualization types
    vis_types = []
    if args.mip:
        vis_types.append("MIP")
    if args.z_slice is not None:
        vis_types.append("Z-Slice")

    if not vis_types:
        print(
            "ERROR: Must specify at least one visualization type (--mip or --z-slice)"
        )
        return 1

    # Get Z-slice max for validation
    if args.z_slice is not None:
        with tifffile.TiffFile(intensity_files[0]) as tif:
            max_z = tif.series[0].shape[0] - 1
        if args.z_slice > max_z:
            print(f"ERROR: Z-slice {args.z_slice} exceeds maximum {max_z}")
            return 1

    # Build options dictionary
    options = {
        "vis_types": vis_types,
        "z_slice": args.z_slice if args.z_slice is not None else 0,
        "fps": args.fps,
        "alpha": args.alpha,
        "contrast_min": args.contrast_min,
        "contrast_max": args.contrast_max,
        "angle": args.angle,
        "crop": tuple(args.crop) if args.crop else None,
        "quality": args.quality,
        "add_frame_info": not args.no_frame_info,
        "output_prefix": args.output_prefix if args.output_prefix else "timeseries",
    }

    print(f"[Headless] Generation options: {options}")

    # Create and run video worker
    class HeadlessVideoWorker(VideoWorker):
        def __init__(self, intensity_files, mask_files, options):
            super().__init__(intensity_files, mask_files, options)
            self.generated_files = []  # Track generated files

        def run(self):
            # Override to track generated files and provide better logging
            try:
                from datetime import datetime

                vis_types = self.options.get("vis_types", [])
                if not vis_types:
                    print("[VideoWorker] No visualization types selected, exiting")
                    return

                print(f"[VideoWorker] Starting video generation")
                print(f"[VideoWorker] Files to process: {len(self.intensity_files)}")
                print(f"[VideoWorker] Visualization types: {vis_types}")
                print(
                    f"[VideoWorker] Options: FPS={self.options.get('fps', 10)}, Quality={self.options.get('quality', 23)}"
                )
                if self.options.get("crop"):
                    print(f"[VideoWorker] Cropping enabled: {self.options['crop']}")
                if self.options.get("angle", 0) != 0:
                    print(
                        f"[VideoWorker] Rotation enabled: {self.options['angle']} degrees"
                    )

                # Process all frames once for all visualization types
                print("[Status] Processing frames for all visualization types...")
                print(
                    f"[VideoWorker] Creating {len(self.intensity_files)} delayed frame processing tasks"
                )

                # Create processing tasks with frame information
                lazy_frames = []
                for i in range(len(self.intensity_files)):
                    # Add frame information to options for each frame
                    frame_options = self.options.copy()
                    frame_options["frame_number"] = i
                    frame_options["total_frames"] = len(self.intensity_files)

                    lazy_frames.append(
                        delayed(process_frame)(
                            self.intensity_files[i], self.mask_files[i], frame_options
                        )
                    )

                print(f"[VideoWorker] Created {len(lazy_frames)} lazy frame tasks")

                # Compute all frames
                print("[Status] Computing frames...")
                print(
                    f"[VideoWorker] Starting computation of {len(lazy_frames)} frames..."
                )

                try:
                    # For large datasets, reduce parallelism to avoid I/O bottlenecks
                    if len(lazy_frames) > 50:
                        print(
                            f"[VideoWorker] Large dataset detected ({len(lazy_frames)} frames), using reduced parallelism"
                        )

                        with dask.config.set(
                            num_workers=4
                        ):  # Limit to 4 workers for I/O-bound tasks
                            all_frames = dask.compute(*lazy_frames, scheduler="threads")
                    else:
                        print(
                            f"[VideoWorker] Using dask threads scheduler for parallel processing"
                        )
                        all_frames = dask.compute(*lazy_frames, scheduler="threads")

                    print(
                        f"[VideoWorker] Successfully computed all {len(all_frames)} frames"
                    )
                except Exception as e:
                    print(f"[VideoWorker] ERROR during frame computation: {e}")
                    print(f"[Finished] Error computing frames: {e}")
                    return

                # Create separate videos for each visualization type
                quality = self.options.get("quality", 23)
                ffmpeg_params = ["-crf", str(quality)]
                print(
                    f"[VideoWorker] Starting video creation for {len(vis_types)} visualization types"
                )
                print(f"[VideoWorker] Video quality setting: CRF {quality}")

                for vis_type in vis_types:
                    print(f"[VideoWorker] Creating {vis_type} video...")

                    # Create descriptive filename with parameters
                    start_ts = min(
                        [get_timestamp_from_filename(f) for f in self.intensity_files]
                    )
                    end_ts = max(
                        [get_timestamp_from_filename(f) for f in self.intensity_files]
                    )
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                    # Build filename components
                    output_prefix = self.options.get("output_prefix", "timeseries")
                    filename_parts = [
                        f"{output_prefix}_{vis_type.lower().replace('-', '_')}",
                        f"ts{start_ts}-{end_ts}",
                        f"frames{len(self.intensity_files)}",
                        f"fps{self.options['fps']}",
                        timestamp,
                    ]

                    # Add optional parameters if they're being used
                    if self.options.get("angle", 0) != 0:
                        filename_parts.append(f"rot{self.options['angle']}")

                    if self.options.get("crop"):
                        x, y, w, h = self.options["crop"]
                        filename_parts.append(f"crop{x}x{y}_{w}x{h}")

                    if vis_type == "Z-Slice":
                        filename_parts.append(f"z{self.options['z_slice']}")

                    output_path = "_".join(filename_parts) + ".mp4"
                    print(f"[Status] Writing {vis_type} video to {output_path}...")
                    print(f"[VideoWorker] Output file: {output_path}")
                    print(f"[VideoWorker] Full path: {Path(output_path).absolute()}")
                    print(
                        f"[VideoWorker] Writing {len(all_frames)} frames at {self.options['fps']} FPS"
                    )

                    # Track the file for final summary
                    self.generated_files.append(output_path)

                    with imageio.get_writer(
                        output_path,
                        fps=self.options["fps"],
                        ffmpeg_params=ffmpeg_params,
                    ) as writer:
                        print(f"[VideoWorker] Video writer initialized for {vis_type}")

                        for i, frame_data in enumerate(all_frames):
                            # Handle both single frame and multi-frame results
                            if isinstance(frame_data, dict):
                                frame = frame_data[vis_type]
                            else:
                                frame = frame_data  # Single type processing

                            writer.append_data(frame)

                            # Update progress less frequently to avoid resource issues
                            if i % 10 == 0 or i == len(all_frames) - 1:
                                print(
                                    f"[Status] Writing {vis_type} video: {i+1}/{len(all_frames)}"
                                )

                    print(f"[Status] Finished {vis_type} video.")

                print("[Finished] All video tasks complete.")
            except Exception as e:
                print(f"[Finished] Error: {e}")

    worker = HeadlessVideoWorker(intensity_files, mask_files, options)

    # Run synchronously in headless mode
    worker.run()

    # Print final summary
    print(f"[Headless] Video generation completed!")
    if worker.generated_files:
        print(f"[Headless] Generated {len(worker.generated_files)} video file(s):")
        for file_path in worker.generated_files:
            full_path = Path(file_path).absolute()
            file_size = (
                full_path.stat().st_size / (1024 * 1024) if full_path.exists() else 0
            )
            print(f"[Headless]   📹 {file_path}")
            print(f"[Headless]      Full path: {full_path}")
            print(f"[Headless]      Size: {file_size:.1f} MB")
    return 0


if __name__ == "__main__":
    import signal
    import sys

    def signal_handler(sig, frame):
        print("\nShutting down gracefully...")
        if "app" in locals():
            app.quit()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # Parse command line arguments
    args = parse_arguments()

    if args.headless:
        # Run in headless mode
        exit_code = run_headless_generation(args)
        sys.exit(exit_code)
    else:
        # Run GUI mode
        app = QApplication(sys.argv)
        launcher = LauncherApp(args.intensity_folder, args.label_folder)

        # Apply command line settings to GUI if provided
        if args.mip:
            launcher.mip_checkbox.setChecked(True)
        if args.z_slice is not None:
            launcher.zslice_checkbox.setChecked(True)
            launcher.z_slice_spinbox.setValue(args.z_slice)
        if args.fps != 10:
            launcher.fps_spinbox.setValue(args.fps)
        if args.quality != 23:
            launcher.quality_slider.setValue(args.quality)
        if args.angle != 0:
            launcher.angle_slider.setValue(int(args.angle))
        if args.crop:
            launcher.crop_enabled_checkbox.setChecked(True)
            launcher.crop_x.setValue(args.crop[0])
            launcher.crop_y.setValue(args.crop[1])
            launcher.crop_w.setValue(args.crop[2])
            launcher.crop_h.setValue(args.crop[3])
        if args.alpha != 0.4:
            launcher.alpha_slider.setValue(int(args.alpha * 100))
        if args.contrast_min != 1:
            launcher.contrast_min_slider.setValue(args.contrast_min)
        if args.contrast_max != 99:
            launcher.contrast_max_slider.setValue(args.contrast_max)
        if args.no_frame_info:
            launcher.frame_info_checkbox.setChecked(False)
        if args.start_ts is not None:
            launcher.start_ts_spinbox.setValue(args.start_ts)
        if args.end_ts is not None:
            launcher.end_ts_spinbox.setValue(args.end_ts)

        launcher.show()

        # Use exec() instead of exec_() for better shutdown handling
        try:
            sys.exit(app.exec())
        except KeyboardInterrupt:
            print("\nApplication interrupted by user")
            app.quit()
            sys.exit(0)
