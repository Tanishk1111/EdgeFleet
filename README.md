# EdgeFleet AI/ML Assessment - Cricket Ball Detection & Tracking

## Overview
This repository contains a complete computer vision pipeline to detect and track a cricket ball in static-camera footage. The system utilizes a fine-tuned **YOLOv8 Nano** model for detection and a custom **Linear Interpolation Tracker** to handle high-speed motion blur and temporary occlusions.

## Repository Structure
* `code/`: Contains the inference script (`inference.py`) and training notebooks.
* `annotations/`: Generated CSV files containing frame-by-frame ball coordinates.
* `results/`: Processed video outputs with trajectory overlays.
* `best.pt`: The fine-tuned YOLOv8 model weights.

## Setup & Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt