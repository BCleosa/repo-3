# Mushroom Classification using Decision Tree

## Overview
This project implements a decision tree classifier to identify edible and poisonous mushrooms based on their physical characteristics. The model achieves high accuracy using a decision tree model.

## Key Features
- Data preprocessing and analysis
- Decision tree classification
- Model evaluation using accuracy, precision, recall, and confusion matrix

## Model Performance
- Accuracy: 100%
- Precision: 1.00
- Recall: 1.00
- F1-score: 1.00

## Dataset
The dataset used is **Mushrooms.csv**, containing categorical features describing mushroom characteristics with two classes:
- **e** : edible
- **p** : poisonous

## Files Description
- `src/train_decision_tree.py`: Script to train the decision tree model
- `src/evaluate_model.py`: Script to evaluate the trained model
- `data/Mushrooms.csv`: Dataset file
- `decisiontree.ipynb`: Notebook for exploratory analysis

## Requirements
- Python 3.11
- pandas
- scikit-learn
- numpy
- matplotlib

## Usage
Train model:
```bash
python src/train_decision_tree.py
