# UAV Bridge Inspection Route Planning - Research Code

## 1. Overview

This repository contains the research code for UAV-based bridge inspection route planning, including route generation, feedback experiments, evaluation, and result verification.

The code is organized for academic reference and experimental reproducibility.

## 2. Project Structure

```text
paper_code/
├── documentation/
├── environment/
├── feedback_lib/
│   └── base/
├── feedback_table5/
├── legacy_support/
├── feedback_run.py
├── feedback_parallel.py
├── feedback_plot.py
├── feedback_publish.py
├── feedback_delivery_check.py
├── feedback_delivery_notes.py
└── README.txt
```

## 3. Code Description

- **feedback_lib/**: Core algorithms for route planning, geometric modeling, observation evaluation, and experimental comparisons.
- **feedback_table5/**: Scripts for processing and verifying feedback experiment results.
- **legacy_support/**: Supporting implementations and earlier code dependencies.
- **documentation/**: Original experimental documentation and reproduction instructions.
- **environment/**: Python package versions and runtime information.
- **feedback_run.py**: Main script for feedback-based route evaluation.
- **feedback_parallel.py**: Parallel execution of feedback experiments.
- **feedback_plot.py**: Visualization of experimental results.
- **feedback_publish.py**: Organization and export of experimental results.
- **feedback_delivery_check.py**: Verification of experimental outputs.
- **feedback_delivery_notes.py**: Generation of experimental summaries.

## 4. Notes

- The files were collected from the original research project. Some filenames were translated into English without modifying the source code.
- Some scripts contain local file paths or references to original filenames that may require adjustment.
- Original point clouds, experimental datasets, and generated results are not included.
- Additional dependencies and input data may be required to reproduce the experiments.
- The code has not been independently verified in a clean environment.

## 5. Usage

The main experimental algorithms are located in `feedback_lib/`.

Refer to the files in `documentation/` for the original experimental procedures and to `environment/` for runtime information.

Before running the experiments, configure the required dependencies, input data, and local paths.