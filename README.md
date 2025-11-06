# Spotify Popularity Predictive Model

## Overview
This project builds and evaluates machine learning models that predict whether a track will achieve high or low popularity on Spotify. The accompanying notebook walks through the full workflow: cleaning raw audio metadata, engineering domain-specific features, balancing the training data, and benchmarking classification algorithms. The resulting XGBoost model delivers robust performance while remaining light enough for practical deployment scenarios.

## Data Preparation
The notebook begins with a systematic preprocessing phase designed to improve data quality and modeling reliability:

- **Column normalization:** Converts all column names to lowercase for consistent programmatic access.
- **Label filtering:** Removes records without `popularity` labels to ensure supervised models train on complete examples.
- **Irrelevant feature removal:** Drops descriptive fields (for example, "similar artist 1" and activity suitability flags) that do not contribute to the classification goal.
- **Genre parsing:** Splits comma-separated genre lists, trims whitespace, and restructures the values for downstream encoding.
- **Categorical identification:** Flags fields such as `explicit`, `key`, and `genre` for appropriate encoding strategies.
- **Exploratory visualization:** Examines class imbalance, categorical distributions, and numerical correlations to understand the data landscape. Notably, the dataset is dominated by hip hop tracks, non-explicit content, and lower popularity scores, while `energy`, `danceability`, and `loudness` correlate positively with popularity.

## Feature Engineering and Resampling
Feature engineering focuses on translating musical attributes into informative signals. The workflow creates ratio-based measures like `loudness_per_energy`, `danceability_energy`, and `speech_vs_positive`, and aggregates lyric embeddings through summary statistics (mean, max, min, standard deviation) to reduce dimensionality. To counteract severe class imbalance, the project applies Synthetic Minority Over-sampling Technique (SMOTE), which synthesizes minority-class examples and ensures balanced exposure during training.

## Modeling Approach
The modeling strategy progresses from interpretable baselines to high-performing gradient boosting:

1. **RandomForest baseline:** Provides quick feedback on feature relevance and highlights the predictive strength of energy-related features and embedding aggregations. Early experiments also explored collapsing the target into binary popularity classes to stabilize performance.
2. **XGBoost optimization:** GridSearchCV tunes parameters such as `learning_rate`, `max_depth`, `n_estimators`, `subsample`, and `colsample_bytree`. The best configuration achieves approximately 80% accuracy, 79.5% F1 score, 78% precision, and 81% recall. Training completes in roughly 3.85 seconds, inference requires about 7 microseconds per track, and the serialized model occupies roughly 0.96 MB.

These results deliver a balance of predictive accuracy and computational efficiency suitable for real-time recommendation or analytics pipelines.

## Technologies
The notebook relies on the following Python ecosystem components:

- **Core data tools:** pandas, numpy
- **Visualization:** seaborn, matplotlib
- **Machine learning:** scikit-learn (data preparation, model evaluation, RandomForest), XGBoost (gradient boosting classifier), imbalanced-learn (SMOTE)

Project dependencies are listed in `requirements.txt` and `environment.yml` for easy environment recreation.

## Repository Structure
- `spotigy_model.ipynb` — primary exploratory data analysis, feature engineering, and modeling notebook.
- `requirements.txt` — Python package list for pip-based setups.
- `environment.yml` — Conda environment definition.

## Getting Started
1. Create a virtual environment using either `python -m venv .venv` or `conda env create -f environment.yml`.
2. Activate the environment and install dependencies (`pip install -r requirements.txt` if you used venv).
3. Launch JupyterLab or Jupyter Notebook and open `spotigy_model.ipynb` to explore the workflow and reproduce the results.

## Future Enhancements
Potential next steps include automating data ingestion from Spotify APIs, deploying the trained model behind a REST endpoint, and integrating model monitoring to track drift in popularity trends over time.
