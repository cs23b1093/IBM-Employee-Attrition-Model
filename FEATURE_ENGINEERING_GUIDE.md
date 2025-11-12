# Feature Engineering Guide

This document explains all the engineered features created in the pipeline.

## 🧩 Feature Categories

### 💼 1. Experience-Based Features

| Feature Name | Formula | Meaning |
|-------------|---------|---------|
| **ExperienceRatio** | YearsAtCompany / (TotalWorkingYears + 1) | Portion of total experience spent at current company. High = loyal employee |
| **ManagerTenureRatio** | YearsWithCurrManager / (YearsAtCompany + 1) | Stability with current manager. Low = frequent manager changes |
| **PromotionGapRatio** | YearsSinceLastPromotion / (YearsAtCompany + 1) | Promotion frequency. High = long gap without promotion |
| **CompanyChangeRate** | NumCompaniesWorked / (TotalWorkingYears + 1) | Job hopping tendency. High = less stable employee |

### 💰 2. Performance / Salary Related Features

| Feature Name | Formula | Meaning |
|-------------|---------|---------|
| **IncomePerYearExp** | MonthlyIncome / (TotalWorkingYears + 1) | Salary fairness based on experience |
| **SalaryHikePerYear** | PercentSalaryHike / (YearsAtCompany + 1) | Growth speed inside company |
| **NormalizedIncome** | MonthlyIncome / (JobLevel + 1) | Income alignment with job level. Detects anomalies |
| **HourlyVsMonthly** | MonthlyIncome / (HourlyRate * 160 + 1) | Checks overtime influence or rate differences |

### 🕒 3. Stability / Satisfaction Indicators

| Feature Name | Formula | Meaning |
|-------------|---------|---------|
| **SatisfactionAvg** | Avg(EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, WorkLifeBalance) | Overall satisfaction composite score |
| **WorkEngagement** | (JobInvolvement + JobSatisfaction) / 2 | Mental involvement and satisfaction level |
| **JobStability** | YearsInCurrentRole / (YearsAtCompany + 1) | Role consistency. Low = frequent transfers/promotions |
| **YearsSinceChange** | YearsSinceLastPromotion + YearsWithCurrManager | Time since any position/manager change. High = monotony |

### ⚙️ 4. Binary / Interaction Features

| Feature Name | Formula | Meaning |
|-------------|---------|---------|
| **OverTime_Income_Interaction** | MonthlyIncome * OverTime | Overtime workers with high vs low income behave differently |
| **DistanceJobSatisfaction** | DistanceFromHome * JobSatisfaction | Far distance + low satisfaction = likely to leave |
| **AgeLevelInteraction** | Age / (JobLevel + 1) | Detects overqualified employees (high ratio) |
| **TrainingPerformanceScore** | TrainingTimesLastYear * PerformanceRating | Training investment vs performance output |
| **StockOptionSatisfaction** | StockOptionLevel * SatisfactionAvg | Stock benefits combined with satisfaction |

## 🎯 Best Practical Features (Shortlist)

If you want the most impactful minimal set:

```python
[
    'ExperienceRatio', 'PromotionGapRatio', 'ManagerTenureRatio',
    'CompanyChangeRate', 'IncomePerYearExp', 'SalaryHikePerYear',
    'SatisfactionAvg', 'WorkEngagement', 'JobStability',
    'DistanceJobSatisfaction', 'OverTime_Income_Interaction'
]
```

## 🔄 PCA Dimensionality Reduction

After creating all engineered features, PCA is applied to:
- Reduce multicollinearity
- Remove redundant information
- Retain 95% of variance (default)
- Speed up model training

The pipeline automatically:
1. Creates all engineered features
2. Applies PCA transformation
3. Reduces dimensions while preserving information

## 📊 Feature Count

- **Original Features**: ~31 columns (after preprocessing)
- **Engineered Features**: +17 new features
- **Total Before PCA**: ~48 features
- **After PCA**: Typically 15-25 components (retaining 95% variance)

## 💡 Why These Features Matter

1. **Experience-Based**: Captures loyalty, stability, and career progression patterns
2. **Salary-Based**: Identifies compensation fairness and growth satisfaction
3. **Satisfaction-Based**: Measures overall employee happiness and engagement
4. **Interaction-Based**: Captures complex relationships between multiple factors

These features help the model understand the "why" behind attrition, not just the "what".
