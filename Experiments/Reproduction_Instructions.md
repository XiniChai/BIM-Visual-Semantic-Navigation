# Reproduction Instructions

This document describes the main procedures for reproducing the experiments reported in the associated study.

## 1. Environment Setup

The CNN experiments were implemented using Python and PyTorch.The experimental environment was:

- Operating system: 64-bit Windows
- CPU: Intel Core i9-12900H
- GPU: NVIDIA RTX 3060 (6 GB VRAM)
- Deep learning framework: PyTorch

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

The ontology-based reasoning experiments were conducted using Protégé 5.6.4 with the SWRLTab and Drools rule engine.

## 2. CNN-Based Spatial Recognition

### 2.1 Dataset Preparation

The `Dataset/` directory contains the image samples and associated metadata used in the experiments.

The CNN dataset consists of 2,592 images from 36 spatial recognition classes, with 72 images per class. The `metadata.json` and `CNN_Recognition/label_mapping.json` files provide the correspondence between image samples, spatial identifiers, and class labels.

The dataset is organized to support the training and evaluation procedures implemented in the training script.

### 2.2 Model Training

The training script is provided in:

`CNN_Recognition/train.py`

The script includes the data preprocessing procedures, model configurations, training parameters, and temporally blocked five-fold cross-validation strategy. Therefore, no separate preprocessing script is required.

The main training settings include:

- Input image size: 256 × 256
- Batch size: 16
- Learning rate: 0.0001
- Optimizer: AdamW
- Weight decay: 0.0001
- Label smoothing: 0.1
- Random seed: 42 + fold index

The trained model checkpoints and training plots are stored in:

`CNN_Recognition/output/`

The selected DenseNet-121 checkpoint used in the external evaluation is:

`CNN_Recognition/output/checkpoints/densenet121_fold5_bs16_lr0.0001_best.pth`

### 2.3 Model Evaluation

The evaluation scripts and associated materials are provided in:

`CNN_Recognition/evaluation/`

These materials include model evaluation, confusion matrix analysis, topology-aware evaluation, and multi-view probability fusion.

## 3. BIM-Based Spatial Representation

The `BIM_Spatial_Model/` directory provides the generated spatial representation data used in this study:

- `spatial_property.xlsx`: Spatial unit properties and associated information.
- `spatial_topology.json`: Spatial adjacency and topology relationships.

These files contain the spatial information generated from the BIM model and used in the subsequent semantic reasoning process.

## 4. Ontology Construction and SWRL Reasoning

The `Ontology_and_SWRL/` directory contains the ontology and semantic reasoning materials.

The main ontology file is:

`Chouse_topology.ttl`

It contains the ontology representation and SWRL rules used in the navigation reasoning experiments. The file can be opened in Protégé 5.6.4. The SWRL rules can be inspected and executed using the SWRLTab with the Drools rule engine.

`SWRL_rules.tex` provides the corresponding rule expressions presented in the manuscript.

## 5. Navigation Reasoning Experiments

The `Navigation_Reasoning/` directory contains Python scripts and experimental outputs for the navigation reasoning experiments:

- `exp1_multiple_spatial/`: Scripts and outputs for the multiple-spatial navigation reasoning experiment.
- `exp5_870_batch/`: Scripts and outputs for the batch navigation reasoning experiment involving 870 start-goal tasks.

The Python scripts in each directory can be used to run the corresponding experiments. The associated output files are also provided for reference.