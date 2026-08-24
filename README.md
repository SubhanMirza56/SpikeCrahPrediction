# Financial News NLP & SPY Market Prediction

**Author:** Muhammad Subhan  
**ID:** LMXG-1.20

## Project Overview

This project is a machine learning and deep learning system that analyzes financial news and predicts short-term SPY market behavior as **CRASH**, **NEUTRAL**, or **SPIKE**.

The system follows an end-to-end pipeline:

```text
Financial News
      ↓
News + SPY Market Alignment
      ↓
Feature Engineering
      ↓
Chronological Train / Validation / Test Split
      ↓
SMOTE on Training Data
      ↓
Classical ML + Deep Learning Models
      ↓
Out-of-Time Evaluation
      ↓
Champion Model
      ↓
Live News Prediction
```

The complete pipeline performs data ingestion and market alignment, extracts NLP, market, time, interaction, and text-derived features, performs a chronological split with leakage auditing, applies SMOTE only to the training partition, trains multiple models, evaluates them, and verifies the live inference engine.

## Target Classes

The model predicts three market-behavior classes:

- **CRASH** — negative short-term market movement
- **NEUTRAL** — limited/no significant movement
- **SPIKE** — positive short-term market movement

The exact target-generation thresholds are defined by the project's data-processing configuration.

## Models

### Classical Machine Learning

- Logistic Regression
- LightGBM
- XGBoost

### Deep Learning

- FinBERT Text Classifier
- Financial Multimodal Fusion Network

## Model Result

The **LightGBM model achieved 86% accuracy** in the reported evaluation.

> Accuracy alone should not be interpreted as guaranteed trading profitability. Financial market performance should also be assessed using Macro F1, precision, recall, per-class F1-score, confusion matrices, and out-of-time evaluation.

## Feature Engineering

The feature-engineering stage combines:

- NLP features
- Market features
- Time features
- Interaction features
- Text-derived information

These features are combined into the feature matrix used for model training.

## Data Splitting and Leakage Prevention

The project uses a **chronological Train / Validation / Test split** rather than a random split. This is important for financial time-series data because future observations should not influence training on earlier observations.

**SMOTE is applied only to the training partition** after the chronological split.

The final evaluation uses an **out-of-time test set**.

## Evaluation

The project evaluates trained models using:

- Accuracy
- Macro F1
- Per-class Precision
- Per-class Recall
- Per-class F1-score
- Confusion matrices
- Model leaderboard

The model artifacts contain the detailed evaluation results and champion-model information.

## Inference

The project includes a reusable `NewsMarketPredictor` for testing new financial headlines.

The inference system reports:

- Predicted market movement
- Confidence
- CRASH probability
- NEUTRAL probability
- SPIKE probability
- VADER sentiment
- Number of detected NER entities

Example flow:

```text
Headline
   ↓
NewsMarketPredictor
   ↓
Feature Extraction
   ↓
Champion Model
   ↓
CRASH / NEUTRAL / SPIKE
```

## Project Structure

```text
Full_App_Pipeline/
├── Artifacts/
├── Fetched_Data/
├── src/
├── templates/
├── accuracy.py
├── Live_App.py
├── Pipeline.py
└── README.md
```

### Main Components

- **Artifacts/** — generated model artifacts, evaluation outputs, cached data, and related files.
- **Fetched_Data/** — fetched or processed market/news datasets.
- **src/** — source modules for configuration, data processing, feature engineering, model training, evaluation, and inference.
- **templates/** — HTML templates used by the web application.
- **accuracy.py** — script for checking/reporting model accuracy.
- **Live_App.py** — application for live news prediction.
- **Pipeline.py** — main project pipeline.
- **README.md** — project documentation.

## Web Application

The project includes a lightweight Python web application for live predictions.

The dashboard can:

- Accept a financial news title.
- Accept an optional summary.
- Generate a CRASH / NEUTRAL / SPIKE prediction.
- Display prediction confidence and probabilities.
- Provide model leaderboard information.

Run the application with the project's configured Python entry point.

## API

The project supports a prediction endpoint that accepts financial news information and returns the model prediction.

Example request:

```json
{
  "title": "Federal Reserve signals a possible rate cut",
  "summary": "Investors reacted positively to the latest monetary policy signals."
}
```

The prediction response can include the predicted movement, confidence, class probabilities, sentiment information, and detected entities.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- XGBoost
- PyTorch
- FinBERT
- NLP / sentiment analysis
- Named Entity Recognition
- SMOTE
- Parquet
- JSON / CSV
- HTML / CSS / JavaScript
- Python HTTP Server

## Reproducibility

For reproducible experiments:

1. Use the same dataset.
2. Use the same project configuration.
3. Preserve the chronological split.
4. Apply SMOTE only to training data.
5. Evaluate on the out-of-time test set.
6. Keep generated artifacts with the corresponding experiment.

## Important Notes

- The system is designed for classification of short-term market behavior, not guaranteed stock-price forecasting.
- An 86% LightGBM accuracy result does not guarantee profitable trading.
- Out-of-time testing is important for evaluating temporal generalization.
- The dashboard is intended for model demonstration and inference, not direct financial trading execution.
- Model artifacts should match the code and dataset version used to produce them.

## Author

**Muhammad Subhan**  
**ID:** LMXG-1.20

## Project Title

**Financial News NLP & SPY Market Prediction System**
