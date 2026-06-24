# Interactive Probabilistic Graph Matching for Robust Superpixel-Based Image Segmentation

Implementation accompanying the paper:

**Interactive Probabilistic Graph Matching for Robust Superpixel-Based Image Segmentation**

Authors:

* Nicolas Tóth
* Patrik Boršoš
* Jiří Pospíchal
* Iveta Dirgová Luptáková

## Overview

This repository contains the implementation of an interactive image segmentation method based on Probabilistic Graph Matching (PGM).

The proposed approach combines:

* SLIC superpixels
* Region Adjacency Graphs (RAG)
* Gaussian Mixture Models (GMM)
* Unary and pairwise potentials
* Iterative probability propagation with restart

The user provides foreground and background seed points, and the algorithm produces a binary object mask through graph-based probabilistic inference.

## Features

* Interactive foreground/background annotation
* SLIC-based superpixel decomposition
* Adaptive GMM appearance modelling
* Graph-based probability propagation
* Binary mask generation
* Object extraction
* Segmentation quality evaluation using IoU and Dice metrics

## System Requirements

* **Operating System:** 
  * Pre-compiled version (`.exe`): **Windows 10/11**
  * Source code version: **Cross-platform** (Windows, macOS, Linux)
* **Python Version:** 3.10 or higher (required for running from source)

## Running the Application

1. Go to the [Releases](https://github.com/NicolasToth/Interactive-PGM-Segmentation/releases) section of this repository.
2. Download the latest `App.exe`.
3. Run the `App.exe` file.
*No additional installation is required for the pre-compiled version.*
### macOS & Linux (From Source)
Since the `.exe` file is a Windows binary, users on macOS or Linux should run the application using the Python interpreter:

1. Clone this repository:
   ```bash
   git clone https://github.com/NicolasToth/Interactive-PGM-Segmentation.git
   cd Interactive-PGM-Segmentation
    ```
   Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
   Run the application:
   ```bash
   python main.py
   ```

## Repository
The latest source code, documentation, and updates are available on GitHub:

https://github.com/NicolasToth/Interactive-PGM-Segmentation

## Usage

1. Click **Load Image** and select an image.
2. Mark foreground regions using **Mark Object**.
3. Mark background regions using **Mark Background**.
4. Optionally adjust:
   * Similarity Sigma
   * Superpixel Density
5. Click **RUN PGM MATCHING**.
6. Review the segmentation result.
7. Optionally evaluate the result against a ground-truth mask using **Evaluate Accuracy**.

## Generated Outputs

The application automatically generates:

* `segmentation_mask.png` – binary segmentation mask
* `extracted_object.png` – extracted foreground object
* `segmented_result.png` – original image with segmentation overlay

## Method

The segmentation pipeline consists of:

1. SLIC superpixel generation
2. Region Adjacency Graph construction
3. Feature extraction in LAB colour space
4. Foreground/background modelling using Gaussian Mixture Models
5. Affinity matrix construction
6. Iterative probabilistic graph matching with restart
7. Binary mask generation

## Citation

If you use this software in your research, please cite:

Tóth, N., Boršoš, P., Pospíchal, J., Dirgová Luptáková, I.  
*Interactive Probabilistic Graph Matching for Robust Superpixel-Based Image Segmentation.*

## License

This repository is provided for academic and research purposes.