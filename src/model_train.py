import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import pickle
import os

class ModelTrainer:
    def __init__(self, model_type='random_forest'):
        """
        Initialize Model Trainer
        model_type: 'random_forest' or 'adaboost'
        """
        self.model_type = model_type
        self.model = None
        self.metrics = {}
        
    def get_model(self):
        """Get the specified model"""
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'adaboost':
            return AdaBoostClassifier(
                n_estimators=100,
                learning_rate=1.0,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}. Use 'random_forest' or 'adaboost'")
    
    def train(self, X_train, y_train):
        """Train the model"""
        print(f"\nTraining {self.model_type} model...")
        self.model = self.get_model()
        self.model.fit(X_train, y_train)
        print("Model training completed!")
        
        # Get feature importance if available
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            print(f"\nTop 10 Important Features:")
            print(feature_importance.head(10).to_string(index=False))
        
        return self.model
    
    def evaluate(self, X, y, dataset_name='Test'):
        """Evaluate the model"""
        print(f"\n{dataset_name} Set Evaluation:")
        print("-" * 50)
        
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y, y_pred_proba)
        
        self.metrics[dataset_name.lower()] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc
        }
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {roc_auc:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_matrix(y, y_pred))
        
        print(f"\nClassification Report:")
        print(classification_report(y, y_pred))
        
        return self.metrics[dataset_name.lower()]
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.model.predict_proba(X)
    
    def save(self, filepath='models/model.pkl'):
        """Save the trained model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"\nModel saved to {filepath}")
    
    @staticmethod
    def load(filepath='models/model.pkl'):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
