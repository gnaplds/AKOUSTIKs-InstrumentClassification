# Musical Instrument Classification using CNN14 Transfer Learning

This repository contains our final project for the **Deep Learning** course. The experiment focuses on classifying short audio clips into five musical instrument classes using transfer learning with **CNN14**, a PANNs model pretrained on AudioSet.

The main goal is to compare how different fine-tuning depths affect classification performance. We use the same dataset split, preprocessing pipeline, training setup, and evaluation procedure across all runs. The only experimental variable is how much of the pretrained CNN14 backbone is unfrozen during training.

## Dataset

The dataset contains **3,500 WAV audio clips** from five instrument classes:

| Instrument | Clips |
|---|---:|
| Flute | 700 |
| Acoustic guitar | 700 |
| Piano | 700 |
| Saxophone | 700 |
| Violin | 700 |

The audio clips were taken from the Kaggle dataset **Musical Instruments in Hybrid Acoustic Contexts**. The dataset is not included in this repository because of its file size, but it can be downloaded from the Kaggle link in the References section.

## Experiment Setup

CNN14 was used as the pretrained backbone, with its original AudioSet classification layer replaced by a new classifier for the five instrument classes. The pipeline is implemented using the **PyTorch** deep learning framework. The experiments compare the following fine-tuning configurations:

| Experiment | Fine-tuning strategy |
|---|---|
| `BL_frozen` | Frozen CNN14 backbone; classifier head only |
| `P1_unfreeze_1` | Last 1 ConvBlock + `fc1` + classifier |
| `P2_unfreeze_2` | Last 2 ConvBlocks + `fc1` + classifier |
| `P3_unfreeze_3` | Last 3 ConvBlocks + `fc1` + classifier |
| `FF_finetune` | Full CNN14 fine-tuning |

The pretrained model file **`Cnn14_mAP=0.431.pth`** was used to initialize CNN14 before fine-tuning. It is not included in this repository, but it can be downloaded from the PANNs pretrained model archive linked in the References section.

## Environment

The experiment was run in a **Lightning.AI Studio** environment. Lightning.AI is a cloud platform for developing and running machine learning workflows with managed compute resources. We used an **A100 GPU** in a Conda environment with **Python 3.12.11**, and the full pipeline notebook completed in under one hour.

## Results

| Experiment | Test Accuracy | Best Validation Accuracy | Train Accuracy | Training Time |
|---|---:|---:|---:|---:|
| `BL_frozen` | 88.00% | 90.00% | 72.77% | 8.8 min |
| `P1_unfreeze_1` | 91.71% | 94.86% | 91.74% | 9.0 min |
| `P2_unfreeze_2` | 93.71% | 95.14% | 95.98% | 9.1 min |
| `P3_unfreeze_3` | 94.00% | 96.29% | 97.59% | 9.2 min |
| `FF_finetune` | **94.86%** | 95.71% | 98.64% | 10.1 min |

## Visual Overview

### Experiment Comparison

![Combined comparison of all experiments](plots/combined_comparison.png)

### Test Accuracy by Configuration

![Test accuracy by fine-tuning configuration](plots/experiment_bar.png)

### Full Fine-Tuning Confusion Matrix

![Confusion matrix for full fine-tuning](plots/confusion_matrix_FF_finetune.png)

### Full Fine-Tuning UMAP Embedding

![UMAP embedding for full fine-tuning](plots/umap_embedding_FF_finetune.png)

## Repository Overview

```text
./
├── outputs/
├── plots/
├── README.md
└── instrument_classification_pipeline.ipynb
```

## References

- [PANNs transfer learning GitHub repository](https://github.com/qiuqiangkong/panns_transfer_to_gtzan)
- [PANNs AudioSet tagging GitHub repository](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [PANNs pretrained model archive](https://zenodo.org/records/3987831)
- [Musical Instruments in Hybrid Acoustic Contexts dataset](https://www.kaggle.com/datasets/jdquijada22/musical-instruments-in-hybrid-acoustic-contexts)
