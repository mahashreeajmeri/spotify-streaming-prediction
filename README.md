# spotify-streaming-prediction

# 🎵 Spotify Streaming Tier Prediction using Machine Learning

## 📌 Project Overview

This project explores whether Spotify tracks can be classified into streaming popularity tiers using their audio features and release characteristics.

The objective is to predict whether a track has achieved **at least 500 million streams** or falls below this threshold using machine learning and neural network models.

The project compares different neural network architectures, optimization algorithms, regularization techniques, and a Ridge Classifier to evaluate their performance on a binary classification task.

This project was completed as part of the **BDA500 – Machine Learning course at Seneca Polytechnic**.

## 🎯 Objectives

- Perform exploratory data analysis (EDA) on Spotify track data.
- Clean and preprocess the dataset.
- Engineer relevant audio and release-related features.
- Build neural network models using NumPy and PyTorch.
- Compare different architectures and activation functions.
- Evaluate optimization algorithms such as Adam, SGD with Momentum, and RMSprop.
- Apply regularization techniques to reduce overfitting.
- Compare neural network models with a Ridge Classifier.
- Evaluate model performance using multiple classification metrics.

## 📊 Dataset

The project uses a Spotify popular songs dataset snapshot from 2023.

- **Original records:** 953 tracks
- **Records after cleaning:** 944 tracks
- **Predictor features:** 13
- **Target variable:** Streaming tier

### Target Variable

| Class | Description |
|---|---|
| 0 | Tracks with fewer than 500 million streams |
| 1 | Tracks with at least 500 million streams |

### Features Used

| Feature | Description |
|---|---|
| artist_count | Number of artists associated with a track |
| bpm | Track tempo |
| key | Musical key |
| mode | Major or minor mode |
| danceability | Danceability score |
| valence | Musical positivity score |
| energy | Energy level |
| acousticness | Acoustic characteristics |
| instrumentalness | Instrumental content |
| liveness | Live performance characteristics |
| speechiness | Speech content |
| track_age_years | Age of the track |
| release_quarter | Quarter of release |

## 🛠️ Technologies & Tools

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Jupyter Notebook

## 🔬 Methodology

### 1. Data Cleaning and Preprocessing

- Removed invalid stream count records.
- Removed duplicate artist/title records.
- Handled missing values using median and most-frequent imputation.
- Standardized numerical features.
- Applied one-hot encoding to categorical features.
- Used a stratified train-validation-test split of 70/15/15.
- Used random seed 42 for reproducibility.
- Applied class weights to address class imbalance.

### 2. Neural Network Architecture

The baseline Multi-Layer Perceptron (MLP) consisted of:

- Input layer: 27 processed features
- Hidden layer 1: 64 neurons with ReLU activation
- Hidden layer 2: 64 neurons with ReLU activation
- Output layer: 2 logits

The baseline model contained 6,082 trainable parameters.

### 3. Model Experiments

The project investigated:

- Network depth: 1, 2, and 3 hidden layers
- Network width: 32, 64, and 128 neurons
- Activation functions: ReLU, LeakyReLU, and Tanh
- Optimizers: Adam, SGD with Momentum, and RMSprop
- Learning rates: 0.0001, 0.001, and 0.01
- Batch sizes: 32, 64, and 256
- Regularization: Dropout and L2 regularization
- Epoch monitoring and early stopping

### 4. Model Comparison

Three models were evaluated:

| Model | Description |
|---|---|
| Model A – Baseline MLP | Two hidden layers with 64 ReLU neurons |
| Model B – Enhanced MLP | Two hidden layers with 128 Tanh neurons, L2 regularization, and early stopping |
| Model C – Ridge Classifier | Class-weighted linear Ridge classifier |

## 📈 Results

### Test Set Performance

| Metric | Baseline MLP | Enhanced MLP | Ridge Classifier |
|---|---:|---:|---:|
| Accuracy | 68.31% | **79.58%** | 63.38% |
| Precision | 50.00% | **70.00%** | 43.86% |
| Recall | 46.67% | **62.22%** | 55.56% |
| F1-Score | 48.28% | **65.88%** | 49.02% |
| ROC-AUC | 70.49% | **82.47%** | 68.00% |

### Key Findings

- The Enhanced MLP achieved the best performance across all reported test metrics.
- Test accuracy improved by 11.27 percentage points compared with the baseline MLP.
- The Enhanced MLP achieved a test F1-score of 0.6588.
- Adam achieved the highest validation F1-score among the tested optimizers.
- RMSprop reached the common validation loss target in fewer epochs than Adam.
- L2 regularization improved validation F1-score.
- Combining Dropout (0.2) and L2 (0.01) reduced the train-test accuracy gap.
- Increasing model complexity without regularization led to overfitting.

## ⚠️ Limitations

- The dataset contains popular tracks rather than all Spotify releases.
- Older tracks have had more time to accumulate streams.
- Emerging artists and newly released tracks may be underrepresented.
- The model's predictions are not guaranteed to generalize to future releases.
- A larger dataset and fixed post-release measurement window would improve evaluation.
- Predictions should not be used as the sole basis for promotional decisions.

## 🚀 Future Improvements

- Incorporate a larger and more diverse Spotify dataset.
- Use temporal validation to evaluate future-release predictions.
- Investigate additional audio and artist-related features.
- Perform hyperparameter optimization.
- Explore advanced neural network architectures.
- Conduct fairness audits across artist groups and release years.
- Develop a deployment-ready prediction interface.


This project was developed for academic and educational purposes.
