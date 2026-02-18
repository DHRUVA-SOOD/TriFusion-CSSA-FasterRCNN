# TriFusion-CSSA-FasterRCNN

## Triple Modality Object Detection

RGB + Thermal + LiDAR (Depth Projection Fusion)

------------------------------------------------------------------------

## Overview

This repository implements a Triple-Modality Faster R-CNN pipeline
using:

-   RGB Images\
-   Thermal Images\
-   LiDAR Point Clouds (projected to depth maps)

The architecture integrates:

-   ResNet50 Backbone (3 parallel branches)
-   Triple CSSA Attention Fusion
-   Feature Pyramid Network (FPN)
-   Faster R-CNN Detection Head

------------------------------------------------------------------------

## Architecture

1.  Three parallel ResNet50 backbones (RGB / Thermal / LiDAR)
2.  Channel-wise attention (ECA-based CSSA fusion)
3.  Multi-scale feature fusion via FPN
4.  RPN + RoI Heads for object detection

Fusion Rule:

Fused Feature = (RGB_att + Thermal_att + LiDAR_att) / 3

------------------------------------------------------------------------

## Required Folder Structure

R-LiViT/ │ ├── R-LiViT_RGB-T/ │ ├── rgb/ │ ├── thermal/ │ └──
annotations/ │ ├── R-LiViT_LiDAR/ │ └── point_clouds/ │ └──
rgb_to_lidar_sequence_mapping.csv

------------------------------------------------------------------------

## Installation

Create environment:

python -m venv streamlit_env
streamlit_env`\Scripts`{=tex}`\activate`{=tex}

Install dependencies:

pip install torch torchvision torchaudio --index-url
https://download.pytorch.org/whl/cu121 pip install numpy pandas tqdm
pillow

------------------------------------------------------------------------

## Training

Run:

python triplem.py

After each epoch the script asks:

Continue training? (y/n)

If 'n', it offers test mode.

------------------------------------------------------------------------

## Test Mode

Requires: - RGB image path - Thermal image path - LiDAR .bin path

Outputs raw Faster R-CNN detections.

------------------------------------------------------------------------

## Output

After training: triple_model.pth

------------------------------------------------------------------------

## Research Notes

-   Triple-stage attention fusion
-   Multi-modal feature aggregation
-   Simplified LiDAR depth projection
-   End-to-end Faster R-CNN training

------------------------------------------------------------------------

For academic and research purposes.
