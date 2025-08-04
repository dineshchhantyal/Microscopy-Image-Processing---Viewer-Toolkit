# Microscopy Image Processing & Viewer Toolkit

A comprehensive Python toolkit designed for scientists and researchers working with large-scale microscopy data. This tool helps you compress, process, and visualize TIFF image sequences, making it easier to work with time-lapse microscopy data and 3D image stacks.

## 🚀 Features

### Core Capabilities

-   **TIFF File Compression**: Intelligent cropping and spatial compression of 3D/4D TIFF stacks
-   **Napari Integration**: Advanced time-series viewer with interactive GUI
-   **Video Generation**: Create MP4 videos from image sequences with multiple visualization modes
-   **Batch Processing**: Efficient processing of large datasets using Dask for parallel computation
-   **Interactive Preview**: Real-time preview with cropping, rotation, and overlay controls

### Visualization Modes

-   **Maximum Intensity Projection (MIP)**: Collapse 3D volumes into 2D projections
-   **Z-Slice Visualization**: View specific slices through 3D volumes
-   **Label Overlays**: Combine intensity images with segmentation masks
-   **Frame Annotations**: Add timestamp and frame information overlays

### Processing Features

-   **Smart Cropping**: Automatically detects bounding boxes based on label content to remove empty space
-   **Rotation Support**: Rotate images at any angle with smooth interpolation
-   **Contrast Enhancement**: Improves image contrast using percentile-based adjustments
-   **Multi-format Support**: Outputs both TIFF and MP4 formats with configurable quality settings

## 📦 Installation

### Requirements

-   Python ≥ 3.10
-   See `requirement.txt` for complete dependency list

### Install Dependencies

```bash
pip install -r requirement.txt
```

### Key Dependencies

-   `numpy>=2.0.0` - Numerical computing
-   `tifffile>=2025.6.0` - TIFF file I/O
-   `napari>=0.6.0` - N-dimensional image viewer
-   `dask>=2025.7.0` - Parallel computing
-   `PyQt6>=6.9.0` - GUI framework
-   `imageio>=2.37.0` - Video generation
-   `scikit-image>=0.25.0` - Image processing

## 🛠 Usage

### 1. Napari Time-Series Viewer

The main application provides both GUI and command-line interfaces for processing image sequences.

#### GUI Mode

```bash
python napari_timeseries_viewer.py /path/to/intensity/images /path/to/label/images
```

#### Headless Mode (Command Line)

```bash
# Generate MIP video
python napari_timeseries_viewer.py /path/to/intensity /path/to/labels --headless --mip --fps 15

# Generate Z-slice video
python napari_timeseries_viewer.py /path/to/intensity /path/to/labels --headless --z-slice 25 --fps 10

# Advanced processing with cropping and rotation
python napari_timeseries_viewer.py /path/to/intensity /path/to/labels \
    --headless --mip --crop 100 50 300 200 --angle 15 --quality 20
```

#### Command Line Options

-   `--mip`: Generate Maximum Intensity Projection videos
-   `--z-slice Z`: Generate Z-slice video at slice index Z
-   `--fps N`: Video frame rate (default: 10)
-   `--quality N`: Video quality CRF value (lower = better, default: 23)
-   `--angle DEG`: Rotation angle in degrees
-   `--crop X Y W H`: Crop region (X, Y, Width, Height)
-   `--alpha A`: Label overlay transparency (0-1, default: 0.4)
-   `--start-ts`, `--end-ts`: Timestamp range filtering
-   `--output-prefix PREFIX`: Custom output filename prefix

### 2. TIFF Compression & Cropping

Use the Jupyter notebook for intelligent volume compression:

```bash
jupyter lab tif-group-crop-based-on-label-size.ipynb
```

This notebook provides:

-   **Global bounding box computation** from label images
-   **Automatic cropping** to remove empty space
-   **Batch processing** of paired intensity/label volumes
-   **Preview functionality** before processing
-   **Folder structure preservation**

#### Workflow Example

1. **Configure paths** in the notebook:

    ```python
    label_directory = "/path/to/label/images"
    image_directory = "/path/to/intensity/images"
    output_base_dir = "/path/to/output"
    ```

2. **Run processing steps**:

    - Compute global bounding box from all labels
    - Preview cropped results
    - Batch crop and save compressed volumes

3. **Output structure**:
    ```
    output/
    ├── 162x160x168/  # Crop dimensions
    │   ├── registered_label_images/
    │   └── registered_images/
    ```

### 3. Simple Command Line Interface

```bash
python main.py
```

Basic entry point for custom processing workflows.

## 📁 Project Structure

```
tif-file-compressor/
├── napari_timeseries_viewer.py     # Main viewer application
├── tif-group-crop-based-on-label-size.ipynb  # Compression notebook
├── main.py                         # Simple CLI entry point
├── requirement.txt                 # Python dependencies
├── pyproject.toml                  # Project configuration
└── README.md                       # This file
```

## 🔧 Configuration

### Expected File Naming Conventions

-   **Intensity files**: `nuclei_reg8_*.tif`
-   **Label files**: `label_reg8_*.tif`
-   Timestamp extraction from numeric suffixes

### Performance Optimization

-   **Large datasets**: Automatic parallelism reduction for >50 frames
-   **Memory management**: Lazy loading with Dask arrays
-   **I/O optimization**: Threaded processing for file operations

## 📊 Output Formats

### Video Files

-   **Format**: MP4 with H.264 encoding
-   **Naming**: Descriptive filenames with parameters
    ```
    timeseries_mip_ts100-200_frames101_fps10_20250204_143052.mp4
    ```
-   **Features**: Frame info overlays, timestamp tracking

### Compressed TIFF Files

-   **Format**: Original TIFF format preserved
-   **Compression**: Spatial cropping based on content analysis
-   **Organization**: Hierarchical folder structure by dimensions

## 🎯 Use Cases

### Scientific Workflows

-   **Time-lapse microscopy**: Process multi-dimensional image sequences
-   **Cell tracking**: Combine intensity and segmentation data
-   **Data compression**: Reduce storage requirements while preserving information
-   **Publication videos**: Generate publication-ready visualizations

### Data Management

-   **Batch processing**: Handle hundreds of large TIFF files efficiently
-   **Quality control**: Preview and validate processing parameters
-   **Archive preparation**: Compress datasets for long-term storage

## 🔍 Technical Details

### Image Processing Pipeline

1. **File Discovery**: Automatic detection of matching intensity/label pairs
2. **Lazy Loading**: Memory-efficient processing with Dask
3. **Processing**: MIP/Z-slice calculation, rotation, cropping
4. **Visualization**: Contrast enhancement, label overlay, text annotation
5. **Output**: Video encoding or compressed TIFF writing

### GUI Components

-   **Interactive preview** with zoom and navigation
-   **Real-time parameter adjustment**
-   **Progress monitoring** for long-running tasks
-   **Multi-tab visualization** for different processing modes

### Performance Features

-   **Parallel processing** with configurable worker counts
-   **Background task execution** with cancellation support
-   **Memory optimization** for large datasets
-   **Efficient file I/O** with chunked processing

## 🤝 Contributing

This toolkit is designed for scientific image processing workflows. Key areas for enhancement:

-   Additional file format support (KLB, OME-TIFF, etc.)
-   Advanced compression algorithms
-   Cloud storage integration
-   Extended visualization modes

## 📄 License

This project is designed for scientific research and image processing applications.

## 🔗 Dependencies & Credits

Built with scientific Python ecosystem:

-   [Napari](https://napari.org/) - N-dimensional image viewer
-   [Dask](https://dask.org/) - Parallel computing
-   [scikit-image](https://scikit-image.org/) - Image processing
-   [tifffile](https://github.com/cgohlke/tifffile) - TIFF I/O

Optimized for microscopy workflows and large-scale image analysis.
