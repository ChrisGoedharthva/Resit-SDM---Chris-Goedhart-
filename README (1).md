# Recommender Systems — Retail Rocket Dataset
**System Development for Marketing | RESIT Assignment**
**Chris Goedhart | Student number: 500876835**

---

## Project Overview

This notebook implements two recommender system techniques on the [Retail Rocket e-commerce dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset). The dataset contains 2,756,101 user interaction events across 235,061 items and 1,407,580 users.

**Techniques implemented:**
- **Technique B:** Content-based User-KNN and Item-KNN
- **Technique D:** Collaborative Filtering — Item-based rating prediction and Item-based classification

---

## Repository Structure

```
├── SDM_resit_RecSys_Chris_Goedhart_500876835.ipynb   # Main notebook
└── README.md                                          # This file
```

---

## Dataset

The Retail Rocket dataset must be downloaded manually from Kaggle and placed in a local folder before running the notebook.

**Required files:**
- `events.csv`
- `item_properties_part1.csv`
- `item_properties_part2.csv`
- `category_tree.csv`

Update the `data_path` variable in Cell 9 to point to your local folder:
```python
data_path = r'C:\path\to\your\data'
```

---

## Notebook Structure

| Chapter | Content |
|---|---|
| 1. Setup & Imports | Libraries, random seed, display settings |
| 2. Data Loading & Inspection | Load CSVs, inspect all three tables, summary of findings |
| 3. Data Cleaning | Column renaming, timestamp conversion, type fixes, duplicate removal |
| 4. EDA & Feature Engineering | Event distribution, conversion funnel, correlation analysis, implicit ratings, item features, user profiles, interaction matrix |
| 5. Technique B | Content-based Item-KNN and User-KNN with K tuning and evaluation |
| 6. Technique D | Item-based CF rating prediction and classification with K tuning and evaluation |
| 7. Evaluation & Recommendation | Results comparison, Top-10 recommendations, practical recommendations, limitations |

---

## Results Summary

| Model | Metric | Score |
|---|---|---|
| Item-KNN (B) | F1@10 | 0.0002 |
| User-KNN (B) | F1@10 | 0.0123 |
| ItemKNN Rating (D) | MAE | 0.0695 |
| ItemKNN Classification (D) | F1 | 0.1231 |

Performance is limited by the dataset's extreme sparsity (>99%) and the dominance of low-intent view events (96.7%). User-KNN is the strongest performer overall.

---

## Requirements

```
python >= 3.10
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

Install all dependencies with:
```
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

---

## How to Run

1. Clone this repository
2. Download the Retail Rocket dataset from Kaggle and update `data_path`
3. Open the notebook in Jupyter or VS Code
4. Run all cells in order from top to bottom

> **Note:** Some cells are computationally expensive due to the dataset size. Expected runtimes are noted in comments throughout the notebook.

---

## Key Design Decisions

- **Implicit ratings** are derived from event types: view=1, addtocart=2, transaction=3
- **One-hot encoding** is applied to `parent_id` (top 30 categories) to prevent false ordinal distances in KNN
- **NearestNeighbors** is used instead of a full cosine similarity matrix to avoid memory errors (full matrix would require 351 GiB)
- **80/10/10 train/validation/test split** with K tuned on validation before final test evaluation
