import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os

class DataPreprocessor:
    def __init__(self, remove_outliers=True):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_encoder = LabelEncoder()
        self.categorical_cols = []
        self.numeric_cols = []
        self.cols_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        self.remove_outliers = remove_outliers
        self.outlier_bounds = {}  # Store IQR bounds for each numeric column
        
    def load_data(self, filepath):
        """Load the dataset"""
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def remove_outliers_iqr(self, df, fit=True):
        """Remove outliers using IQR method"""
        if not self.remove_outliers:
            return df
        
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if fit:
            print("Detecting and removing outliers using IQR method...")
            initial_rows = len(df)
            
            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Store bounds for transform
                self.outlier_bounds[col] = {'lower': lower_bound, 'upper': upper_bound}
                
                # Remove outliers
                df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            
            removed_rows = initial_rows - len(df)
            print(f"Removed {removed_rows} outlier rows ({removed_rows/initial_rows*100:.2f}%)")
        else:
            # For new data, cap outliers instead of removing
            for col in numeric_cols:
                if col in self.outlier_bounds:
                    lower = self.outlier_bounds[col]['lower']
                    upper = self.outlier_bounds[col]['upper']
                    df[col] = df[col].clip(lower=lower, upper=upper)
        
        return df
    
    def clean_data(self, df):
        """Clean and prepare data"""
        df = df.copy()
        
        # Drop unnecessary columns
        df = df.drop(columns=[col for col in self.cols_to_drop if col in df.columns], errors='ignore')
        
        # Handle missing values
        if df.isnull().sum().sum() > 0:
            print("Handling missing values...")
            df = df.fillna(df.median(numeric_only=True))
            df = df.fillna(df.mode().iloc[0])
        
        return df
    
    def encode_target(self, y, fit=True):
        """Encode target variable"""
        if fit:
            return self.target_encoder.fit_transform(y)
        return self.target_encoder.transform(y)
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical variables"""
        df = df.copy()
        
        if fit:
            self.categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            print(f"Encoding {len(self.categorical_cols)} categorical features...")
            
            for col in self.categorical_cols:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
        else:
            for col in self.categorical_cols:
                if col in df.columns:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def scale_features(self, X, fit=True):
        """Scale numeric features"""
        if fit:
            self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            print(f"Scaling {len(self.numeric_cols)} numeric features...")
            X_scaled = self.scaler.fit_transform(X[self.numeric_cols])
        else:
            X_scaled = self.scaler.transform(X[self.numeric_cols])
        
        X_scaled_df = pd.DataFrame(X_scaled, columns=self.numeric_cols, index=X.index)
        
        # Add back non-numeric columns if any
        non_numeric_cols = [col for col in X.columns if col not in self.numeric_cols]
        for col in non_numeric_cols:
            X_scaled_df[col] = X[col].values
        
        return X_scaled_df
    
    def split_data(self, df, target_col='Attrition', test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        print(f"Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test...")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def fit_transform(self, df, target_col='Attrition'):
        """Complete preprocessing pipeline for training"""
        # Clean data
        df = self.clean_data(df)
        
        # Remove outliers (only during training)
        df = self.remove_outliers_iqr(df, fit=True)
        
        # Split features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Encode target
        y_encoded = self.encode_target(y, fit=True)
        
        # Encode categorical features
        X_encoded = self.encode_categorical(X, fit=True)
        
        # Scale features
        X_scaled = self.scale_features(X_encoded, fit=True)
        
        return X_scaled, y_encoded
    
    def transform(self, df, target_col=None):
        """Transform new data using fitted preprocessor"""
        # Clean data
        df = self.clean_data(df)
        
        # Cap outliers for new data (don't remove rows)
        df = self.remove_outliers_iqr(df, fit=False)
        
        if target_col and target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            y_encoded = self.encode_target(y, fit=False)
        else:
            X = df
            y_encoded = None
        
        # Encode categorical features
        X_encoded = self.encode_categorical(X, fit=False)
        
        # Scale features
        X_scaled = self.scale_features(X_encoded, fit=False)
        
        if y_encoded is not None:
            return X_scaled, y_encoded
        return X_scaled
    
    def save(self, filepath='models/preprocessor.pkl'):
        """Save the preprocessor"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Preprocessor saved to {filepath}")
    
    @staticmethod
    def load(filepath='models/preprocessor.pkl'):
        """Load the preprocessor"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
