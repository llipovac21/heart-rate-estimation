
# rPPG Heart Rate Estimation

## Overview

A Python-based application for contactless heart rate estimation from video recordings using remote photoplethysmography (rPPG), computer vision and digital signal processing.

## Project Objectives

- Detect and track faces in video recordings.
- Extract regions of interest (ROI).
- Extract RGB signals from skin regions.
- Reduce noise and motion artifacts.
- Estimate heart rate in beats per minute (BPM).
- Implement and compare GREEN, CHROM and POS algorithms.
- Visualize and evaluate the results.

## Technologies

- Python
- OpenCV
- NumPy
- SciPy
- Matplotlib

## Installation

Clone the repository and navigate to the project directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

