import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import pickle
import os

class FeatureEngineer:
    def __init__(self, n_components=0.95):
        """
        Initialize Feature Engineer
        n_components: number of PCA components or variance to retain (0.95 = 95% variance)
        """
        self.n_components = n_components
        self.pca = None
        self.numeric_features = None
        
    def create_features(self, df):
        """Create comprehensive engineered features from existing ones"""
        df = df.copy()
        
        # ========== 1. EXPERIENCE-BASED FEATURES ==========
        # Loyalty and tenure indicators
        df['ExperienceRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
        df['ManagerTenureRatio'] = df['YearsWithCurrManager'] / (df['YearsAtCompany'] + 1)
        df['PromotionGapRatio'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
        df['CompanyChangeRate'] = df['NumCompaniesWorked'] / (df['TotalWorkingYears'] + 1)
        
        # ========== 2. PERFORMANCE / SALARY RELATED FEATURES ==========
        # Income fairness and growth indicators
        df['IncomePerYearExp'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)
        df['SalaryHikePerYear'] = df['PercentSalaryHike'] / (df['YearsAtCompany'] + 1)
        df['NormalizedIncome'] = df['MonthlyIncome'] / (df['JobLevel'] + 1)
        df['HourlyVsMonthly'] = df['MonthlyIncome'] / (df['HourlyRate'] * 160 + 1)
        
        # ========== 3. STABILITY / SATISFACTION INDICATORS ==========
        # Composite satisfaction and engagement scores
        df['SatisfactionAvg'] = (
            df['EnvironmentSatisfaction'] + 
            df['JobSatisfaction'] + 
            df['RelationshipSatisfaction'] + 
            df['WorkLifeBalance']
        ) / 4
        
        df['WorkEngagement'] = (df['JobInvolvement'] + df['JobSatisfaction']) / 2
        df['JobStability'] = df['YearsInCurrentRole'] / (df['YearsAtCompany'] + 1)
        df['YearsSinceChange'] = df['YearsSinceLastPromotion'] + df['YearsWithCurrManager']
        
        # ========== 4. BINARY / INTERACTION FEATURES ==========
        # Complex interactions between features
        df['OverTime_Income_Interaction'] = df['MonthlyIncome'] * (df['OverTime'] == 'Yes').astype(int)
        df['DistanceJobSatisfaction'] = df['DistanceFromHome'] * df['JobSatisfaction']
        df['AgeLevelInteraction'] = df['Age'] / (df['JobLevel'] + 1)
        
        # Additional useful interactions
        df['TrainingPerformanceScore'] = df['TrainingTimesLastYear'] * df['PerformanceRating']
        df['StockOptionSatisfaction'] = df['StockOptionLevel'] * df['SatisfactionAvg']
        
        return df
    
    def apply_pca(self, X_train, X_test=None):
        """Apply PCA for dimensionality reduction"""
        # Identify numeric columns for PCA
        self.numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        if self.pca is None:
            self.pca = PCA(n_components=self.n_components, random_state=42)
            X_train_pca = self.pca.fit_transform(X_train[self.numeric_features])
            print(f"PCA: Reduced from {len(self.numeric_features)} to {self.pca.n_components_} components")
            print(f"Explained variance: {self.pca.explained_variance_ratio_.sum():.4f}")
        else:
            X_train_pca = self.pca.transform(X_train[self.numeric_features])
        
        # Create DataFrame with PCA components
        pca_columns = [f'PC{i+1}' for i in range(self.pca.n_components_)]
        X_train_pca_df = pd.DataFrame(X_train_pca, columns=pca_columns, index=X_train.index)
        
        if X_test is not None:
            X_test_pca = self.pca.transform(X_test[self.numeric_features])
            X_test_pca_df = pd.DataFrame(X_test_pca, columns=pca_columns, index=X_test.index)
            return X_train_pca_df, X_test_pca_df
        
        return X_train_pca_df
    
    def fit_transform(self, X_train, X_test=None):
        """Complete feature engineering pipeline"""
        print("Creating engineered features...")
        X_train_eng = self.create_features(X_train)
        
        if X_test is not None:
            X_test_eng = self.create_features(X_test)
            print("Applying PCA...")
            X_train_pca, X_test_pca = self.apply_pca(X_train_eng, X_test_eng)
            return X_train_pca, X_test_pca
        
        print("Applying PCA...")
        X_train_pca = self.apply_pca(X_train_eng)
        return X_train_pca
    
    def save(self, filepath='models/feature_engineer.pkl'):
        """Save the feature engineer"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Feature engineer saved to {filepath}")
    
    @staticmethod
    def load(filepath='models/feature_engineer.pkl'):
        """Load the feature engineer"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
