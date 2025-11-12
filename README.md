# Employee Attrition Prediction Pipeline

A complete machine learning pipeline for predicting employee attrition with feature engineering, PCA dimensionality reduction, and model training.

## Project Structure

```
.
├── src/
│   ├── preprocessing.py       # Data cleaning, encoding, and scaling
│   ├── feature_engineering.py # Feature creation and PCA reduction
│   ├── model_train.py         # Model training and evaluation
│   └── pipeline.py            # Main pipeline orchestrator
├── models/                    # Saved models (created automatically)
├── employee_attrition_data.csv
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the Complete Pipeline

```bash
cd src
python pipeline.py
```

The pipeline automatically trains and evaluates **BOTH models** (Random Forest and AdaBoost) and shows a comparison.

### Configuration Options

Edit `pipeline.py` to customize:

- `PCA_COMPONENTS`: Set to 0.95 (95% variance) or specific number of components

Both Random Forest and AdaBoost models are trained automatically.

## Pipeline Steps

1. **Data Preprocessing**
   - Load dataset
   - Clean data (remove unnecessary columns, handle missing values)
   - Encode categorical variables
   - Scale numeric features
   - Split into train/test sets (80/20)

2. **Feature Engineering**
   - Create derived features:
     - Experience metrics (YearsPerCompany, TenureRatio)
     - Satisfaction composite score
     - Income-related features
     - Career progression indicators
   - Apply PCA for dimensionality reduction

3. **Model Training**
   - Train Random Forest model
   - Train AdaBoost model
   - Display feature importance for both

4. **Model Evaluation**
   - Evaluate both models separately
   - Show metrics for each: Accuracy, Precision, Recall, F1 Score, ROC AUC
   - Confusion matrix and classification report for both
   
5. **Model Comparison**
   - Side-by-side comparison table
   - Highlight best performing model
   - Determine winner by F1 Score

6. **Save Artifacts**
   - Preprocessor, Feature Engineer, and both models saved to `models/` folder

## Features Created

- `YearsPerCompany`: Average years per company worked
- `YearsWithoutPromotion`: Years since last promotion
- `TenureRatio`: Ratio of years at company to total working years
- `SatisfactionScore`: Average of all satisfaction metrics
- `IncomePerYear`: Income per year of experience
- `SalaryHikeToIncome`: Salary hike relative to income
- `DistanceToIncomeRatio`: Distance from home relative to income
- `OvertimeFlag`: Binary overtime indicator
- `PromotionRate`: Promotion frequency
- `RoleStability`: Time in current role relative to tenure

## Output

The pipeline generates:
- **Two trained models** (Random Forest & AdaBoost) with full evaluation metrics
- **Comparison table** showing which model performs better on each metric
- Saved pipeline components in `models/` folder:
  - `preprocessor.pkl`
  - `feature_engineer.pkl`
  - `random_forest_model.pkl`
  - `adaboost_model.pkl`
- Performance summary with best model recommendation
