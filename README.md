# Penguin Species Classification

A machine learning project that predicts penguin species (**Adelie**, **Chinstrap**, **Gentoo**) from physical measurements, comparing five classic classification algorithms on the well-known **Palmer Penguins** dataset.

## Overview

This project builds a complete ML pipeline:

1. Exploratory Data Analysis (distributions, correlations, missing values)
2. Data preprocessing (encoding categorical features, scaling, handling missing values)
3. Training and comparing 5 classifiers: Logistic Regression, KNN, Decision Tree, Random Forest, SVM
4. Evaluation using Accuracy, Precision, Recall, and F1-Score
5. Visualizations: confusion matrices, feature importance, model comparison charts

## Dataset

The [Palmer Penguins dataset](https://github.com/mwaskom/seaborn-data/blob/master/penguins.csv) contains physical measurements (bill length/depth, flipper length, body mass, sex, island) for 3 penguin species collected in the Palmer Archipelago, Antarctica. The dataset is loaded directly from a public URL — no manual download needed.

## Tech Stack

- **Python 3**
- **pandas**, **numpy** — data manipulation
- **scikit-learn** — machine learning models & metrics
- **matplotlib**, **seaborn** — data visualization

## Project Structure

```
penguin-species-classification/
├── penguin_classification.py   # main script: EDA, preprocessing, training, evaluation
├── requirements.txt            # Python dependencies
├── outputs/                    # generated plots
└── README.md
```

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/<your-username>/penguin-species-classification.git
cd penguin-species-classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the script:
```bash
python penguin_classification.py
```

Generated plots will be saved in the `outputs/` folder.

## Results

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| SVM                 | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| Random Forest       | 1.0000   | 1.0000    | 1.0000 | 1.0000   |
| KNN                 | 0.9851   | 0.9861    | 0.9851 | 0.9852   |
| Decision Tree       | 0.9552   | 0.9590    | 0.9552 | 0.9556   |

## Key Findings

- The three species are highly separable given the physical measurements — several models (Logistic Regression, SVM, Random Forest) achieve perfect accuracy on the test set.
- **Flipper length** and **bill length** are the most important features for distinguishing species (via Random Forest feature importance).
- Decision Tree, while interpretable, is more prone to overfitting/variance and shows comparatively lower generalization performance here.

## Author

**Assia Ettahri** — Computer Science & AI student
