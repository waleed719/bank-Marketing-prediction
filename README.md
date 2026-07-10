# Term Deposit Subscription Prediction and Customer Targeting Analysis

## Problem Statement
Banks continuously execute direct marketing campaigns (e.g., phone calls) to convince customers to subscribe to term deposits. However, contacting customers randomly is expensive, inefficient, and potentially bothersome to customers who have zero interest in the product. The core problem is **how to identify customers with a higher likelihood of subscribing so that marketing resources can be allocated efficiently.**

## Business Objective
The objective of this project is to build an Explainable Machine Learning classification model that predicts a customer's probability of subscribing to a term deposit. By ranking customers by this predicted probability, the bank can optimize its campaign strategy—maximizing the capture of actual subscribers while minimizing wasted calls on non-subscribers.

## Dataset
This project uses the **Bank Marketing Dataset** from the UCI Machine Learning Repository. It contains demographic, financial, and campaign-related information about bank customers, alongside the binary target variable `y` (whether the customer subscribed to a term deposit).

## Project Workflow
```text
Business Problem Definition → Dataset Understanding → Exploratory Data Analysis 
→ Feature Availability & Target Leakage Analysis → Train/Test Split (Stratified) 
→ Preprocessing Pipeline (Scaling & OneHotEncoding) → Baseline Modeling 
→ Advanced Modeling (Logistic Regression, Random Forest, XGBoost) 
→ Model Evaluation & Precision-Recall Analysis → Threshold Optimization 
→ Global & Local SHAP Explainability → Customer Priority Segmentation 
→ Business Recommendations
```

## Models
The project trained and evaluated models in increasing order of complexity:
1. **Dummy Classifier:** Established a naive baseline (predicting the majority class).
2. **Logistic Regression:** Established a strong, interpretable linear baseline.
3. **Random Forest:** Introduced an ensemble bagging approach to capture non-linear interactions.
4. **XGBoost:** Applied gradient boosting to maximize predictive performance.

## Evaluation Metrics
Because the target class is highly imbalanced (~11.6% subscribers), relying on standard Accuracy is deeply misleading. Instead, this project uses:
* **F1-Score:** The harmonic mean of precision and recall.
* **ROC-AUC:** Measures the model's ability to rank positive instances higher than negative instances.
* **Precision-Recall Analysis & PR-AUC:** Crucial for imbalanced datasets, it visualizes the tradeoff between capturing subscribers (Recall) and minimizing wasted marketing calls (Precision).
* **Confusion Matrices:** Provides a direct business translation of True Positives, False Positives, False Negatives, and True Negatives.

## Key Findings
1. **Target Leakage Discovery:** The `duration` feature (last contact duration) is highly predictive but creates a deployment-time feature availability problem. Since we do not know the call duration *before* we make the call, including it artificially inflates performance (from 0.77 ROC-AUC up to 0.92 ROC-AUC). We selected the **Pre-Contact XGBoost model** (excluding `duration`) to ensure real-world deployment realism.
2. **Threshold Optimization:** The default 0.50 probability threshold is suboptimal. By analyzing probability thresholds, we found that lowering the threshold to `0.35` allows the bank to target only **~35% of the customer base** while still capturing **~71% of all actual subscribers**. 

## Explainable AI (XAI)
To build trust with stakeholders, we applied **SHAP (SHapley Additive exPlanations)** to break open the XGBoost "black box":
* **Global Analysis:** Revealed that missing contact information (`contact_unknown`), average yearly `balance`, and the `day` of the month are the massive drivers of predictions across the entire dataset.
* **Local Case Studies:** Audited 5 specific individual predictions (Confident True Positive, Confident True Negative, False Positive, False Negative, Borderline) using SHAP Waterfall plots to demonstrate exactly how positive and negative feature values competed to form the final probability.

## Business Recommendations
1. **Focus on 'Very High' and 'High' Priority Tiers:** Grouping customers by predicted probability into tiers proves that the model successfully isolates high-conversion customers. Resources should be deployed heavily here.
2. **Stop calling the 'Low Priority' Tier:** The bottom 40% of the scored database has a near-zero subscription rate. Calling them is a waste of time and money.
3. **Collect better contact data:** The SHAP analysis revealed that an 'unknown' contact communication type is a massive red flag for conversion. Improving data quality at the point of contact collection will improve future campaign success.

## Project Structure
```text
bank-marketing-prediction/
│
├── data/
│   ├── raw/                 # Contains the raw bank-full.csv dataset
│   └── processed/
│
├── notebooks/
│   ├── 03_modeling.ipynb        # Data prep, modeling, threshold analysis, evaluation
│   └── 04_explainability.ipynb  # Global/Local SHAP analysis, business segmentation
│
├── models/
│   └── best_model_xgb_precontact.pkl # Saved XGBoost pipeline (preprocessor + model)
│
├── app/
│   └── main.py                  # Streamlit web dashboard for deployment
│
├── requirements.txt
└── README.md
```

## Installation
1. Clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
3. Activate the environment and install dependencies:
   ```bash
   # On Windows
   venv\Scripts\activate
   # On Mac/Linux
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

## Usage
To reproduce the analysis:
1. Ensure `bank-full.csv` is located in `data/raw/`.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Run `notebooks/03_modeling.ipynb` top-to-bottom to train and evaluate the models.
4. Run `notebooks/04_explainability.ipynb` top-to-bottom to load the saved model and perform SHAP analysis.
5. Launch the Marketing Portal Dashboard:
   ```bash
   streamlit run app/main.py
   ```

## Future Improvements
* **Hyperparameter Tuning:** Conduct a randomized search CV to fine-tune XGBoost parameters.
* **Probability Calibration:** Use `CalibratedClassifierCV` to ensure predicted probabilities strictly match observed frequencies.
* **Cost-Sensitive Optimization:** Introduce actual dollar amounts (cost of a call vs. lifetime value of a deposit) to perfectly optimize the decision threshold.
