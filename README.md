# BIM-Visual-Semantic-Navigation

## Overview

This repository provides the implementation materials and supplementary data for the study:

**A Vision-Driven BIM Semantic Reasoning Framework for Indoor Robotic Spatial Cognition and Recognition**

The proposed framework integrates CNN-based visual spatial recognition, BIM-based spatial representation, ontology construction, and SWRL-based semantic reasoning to support fine-grained indoor spatial localization and topology-constrained local navigation reasoning.

## Repository Structure

The repository is organized as follows:

```text
BIM-Visual-Semantic-Navigation/
│
├── README.md
├── requirements.txt
│
├── Dataset/
│   ├── images/
│   ├── multi-view_spatial_images/
│   └── metadata.json
│
├── CNN_Recognition/
│   ├── train.py
│   ├── label_mapping.json
│   ├── evaluation/
│   │   ├── probability_based_fusion/
│   │   ├── confusion_matrix/
│   │   ├── topology_aware_evaluation_results.py
│   │   └── topology_aware_evaluation_metrics.py
│   └── output/
│       ├── checkpoints/
│       └── plots/
│
├── BIM_Spatial_Model/
│   ├── spatial_property.xlsx
│   └── spatial_topology.json
│
├── Ontology_and_SWRL/
│   ├── cellfie/
│   ├── Chouse_topology.ttl
│   └── SWRL_rules.tex
│
├── Navigation_Reasoning/
│   ├── exp1_multiple_spatial/
│   └── exp5_870_batch/
│
└── Experiments/
    └── reproduction_instructions.md
```

### Main Directory and File Descriptions

| Directory / File | Description |
|---|---|
| `Dataset/images/` | Image samples used for CNN spatial recognition training and evaluation. |
| `Dataset/multi-view_spatial_images/` | Independent multi-view images used for external spatial recognition evaluation. |
| `Dataset/metadata.json` | Metadata associated with the image samples and spatial identifiers. |
| `CNN_Recognition/train.py` | CNN training script, including preprocessing, model configurations, and temporally blocked five-fold cross-validation. |
| `CNN_Recognition/label_mapping.json` | Mapping between spatial identifiers and CNN class labels. |
| `CNN_Recognition/evaluation/` | Evaluation scripts and materials for model comparison, confusion matrix analysis, topology-aware evaluation, and multi-view probability fusion. |
| `CNN_Recognition/output/checkpoints/` | Trained CNN model checkpoints, including the selected DenseNet-121 model. |
| `CNN_Recognition/output/plots/` | Training and evaluation plots. |
| `BIM_Spatial_Model/` | Generated BIM spatial properties and topology relationships used in the experiments. |
| `Ontology_and_SWRL/` | Ontology representation, SWRL rules, and related materials. |
| `Navigation_Reasoning/` | Python scripts and outputs for the multiple-spatial and batch navigation reasoning experiments. |
| `Experiments/reproduction_instructions.md` | Instructions for reproducing the main experimental procedures. |

## Environment

The CNN experiments were implemented using Python and PyTorch. The software dependencies are listed in `requirements.txt`.

The experiments were conducted on a 64-bit Windows system equipped with an Intel Core i9-12900H processor and an NVIDIA RTX 3060 GPU (6 GB VRAM).

Protégé 5.6.4 with the SWRLTab and Drools rule engine was used for ontology-based semantic reasoning.

## Data Availability

The repository provides representative samples of the image dataset and associated spatial metadata. The complete dataset is not publicly available due to data-sharing restrictions.

## Reproducibility

Instructions for the main experimental procedures are provided in `Experiments/reproduction_instructions.md`.

The CNN training script includes the data preprocessing procedures, model configurations, and temporally blocked five-fold cross-validation strategy. No separate preprocessing script is required.

## Contact Information

For questions regarding the source code, experimental procedures, or materials provided in this repository, please contact:

**Corresponding Author**
Name: Aiyu Zhu
Institution: Yango University, Fuzhou, China
Email: a.zhu@ygu.edu.cn

First Author
Name: Xini Chai
Institution: School of Architecture, Southeast University
Email: chaixini@126.com
