# M3-Final-Hackathon-Ranked-19-
A regression pipeline built to minimize MAE. Features target log-transformation, custom feature engineering, and a weighted blend of H2O AutoML deep-search models.

# 🏠 M3 Final Hackathon: Property Target Prediction
**Predicting Continuous Targets using H2O AutoML and Weighted Blending**

## 📌 Project Overview
This repository contains the end-to-end regression workflow for the **M3 Final Hackathon**. The objective was to predict a continuous target variable (related to property/housing features) while strictly minimizing **Mean Absolute Error (MAE)**. 

## 🏆 Results Summary
* **Final Rank:** 19th Place 
* **Evaluation Metric:** MAE
* **Best Model:** Weighted Blend of H2O AutoML Stacked Ensembles
* **Final MAE:** 8.708

## 🛠️ Technical Workflow

### 1. Data Pre-processing & Normalization
* **Target Transformation:** Identified a massive left skew in the target variable. Applied a logarithmic transformation to normalize the distribution, ensuring the models trained on stable, interpretable data (converting log-MAE back to standard MAE for final evaluation).
* **Feature Separation:** Segmented features into categorical groups (region, equipment type, solar) and continuous numerical measurements (rooms, bedrooms, children).
* **Noise Reduction:** Dropped ID columns to prevent the model from memorizing false information.

### 2. Feature Engineering & The Overfitting Challenge
* Developed advanced interaction features, including:
  * `Square Footage per Room`
  * `Square Footage per Person`
  * `Size-to-Age Index`
* **Diagnosis:** While these engineered features improved the local MAE (8.7), they caused the model to overfit the training data and fail to generalize effectively on the unseen test set. 

### 3. Model Evolution & AutoML Deep Search
1. **Baseline:** Started with a simple regression on the log-transformed target (MAE: ~9.3).
2. **Initial H2O AutoML (10 mins):** Ran a baseline automated search to benchmark top model types, dropping the Kaggle MAE to ~7.8.
3. **Random Forest Benchmarking:** Manually validated various Random Forest configurations, determining they performed worse than the AutoML stacked ensembles.
4. **H2O Deep Search (20 mins):** Deployed a deeper AutoML search, identifying a highly effective Stacked Ensemble consisting of GBMs and XGBoosts.

### 4. Final Solution: The Blended Approach
To solve the variance tradeoff between the original and engineered datasets, the final submission utilized a **Weighted Blend**:
* **Component A:** An H2O Deep Search model trained *exclusively* on the original features (to prevent overfitting).
* **Component B:** An H2O Deep Search model trained on the engineered features (to capture complex ratios).
* **Outcome:** Blending these models balanced the underfitting/overfitting dynamic, resulting in a highly stable final Kaggle MAE of 8.708.

## 📂 Project Structure
```text
├── data/               # Training and Testing Data
├── notebooks/          # Full EDA, Feature Engineering, and Modeling
├── submissions/        # Kaggle CSV export files
└── README.md
