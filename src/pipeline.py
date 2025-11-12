import sys
import os
import pandas as pd
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_train import ModelTrainer

class MLPipeline:
    def __init__(self, data_path, pca_components=0.95):
        """
        Initialize ML Pipeline
        data_path: path to the dataset
        pca_components: number of PCA components or variance to retain
        """
        self.data_path = data_path
        self.pca_components = pca_components
        
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer(n_components=pca_components)
        
        # Initialize both models
        self.rf_trainer = ModelTrainer(model_type='random_forest')
        self.ada_trainer = ModelTrainer(model_type='adaboost')
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.all_results = {}
    
    def run(self):
        """Run the complete ML pipeline"""
        print("="*70)
        print("EMPLOYEE ATTRITION PREDICTION PIPELINE")
        print("="*70)
        
        # Step 1: Load and preprocess data
        print("\n[STEP 1] DATA PREPROCESSING")
        print("-"*70)
        df = self.preprocessor.load_data(self.data_path)
        
        # Split data first
        X_train_raw, X_test_raw, y_train, y_test = self.preprocessor.split_data(df, target_col='Attrition')
        
        # Preprocess train data
        X_train_preprocessed, y_train_encoded = self.preprocessor.fit_transform(
            pd.concat([X_train_raw, y_train], axis=1), 
            target_col='Attrition'
        )
        
        # Preprocess test data
        X_test_preprocessed, y_test_encoded = self.preprocessor.transform(
            pd.concat([X_test_raw, y_test], axis=1),
            target_col='Attrition'
        )
        
        # Step 2: Feature engineering and PCA
        print("\n[STEP 2] FEATURE ENGINEERING & DIMENSIONALITY REDUCTION")
        print("-"*70)
        X_train_final, X_test_final = self.feature_engineer.fit_transform(
            X_train_preprocessed, 
            X_test_preprocessed
        )
        
        self.X_train = X_train_final
        self.X_test = X_test_final
        self.y_train = y_train_encoded
        self.y_test = y_test_encoded
        
        # Step 3: Train BOTH models
        print("\n[STEP 3] MODEL TRAINING - TRAINING BOTH MODELS")
        print("="*70)
        
        # Train Random Forest
        print("\n🌲 RANDOM FOREST MODEL")
        print("-"*70)
        self.rf_trainer.train(self.X_train, self.y_train)
        
        # Train AdaBoost
        print("\n🚀 ADABOOST MODEL")
        print("-"*70)
        self.ada_trainer.train(self.X_train, self.y_train)
        
        # Step 4: Evaluate BOTH models
        print("\n[STEP 4] MODEL EVALUATION - COMPARING BOTH MODELS")
        print("="*70)
        
        # Evaluate Random Forest
        print("\n" + "🌲 RANDOM FOREST - PERFORMANCE METRICS")
        print("="*70)
        rf_train_metrics = self.rf_trainer.evaluate(self.X_train, self.y_train, dataset_name='Train')
        rf_test_metrics = self.rf_trainer.evaluate(self.X_test, self.y_test, dataset_name='Test')
        
        # Evaluate AdaBoost
        print("\n" + "🚀 ADABOOST - PERFORMANCE METRICS")
        print("="*70)
        ada_train_metrics = self.ada_trainer.evaluate(self.X_train, self.y_train, dataset_name='Train')
        ada_test_metrics = self.ada_trainer.evaluate(self.X_test, self.y_test, dataset_name='Test')
        
        # Store all results
        self.all_results = {
            'random_forest': {
                'train_metrics': rf_train_metrics,
                'test_metrics': rf_test_metrics
            },
            'adaboost': {
                'train_metrics': ada_train_metrics,
                'test_metrics': ada_test_metrics
            }
        }
        
        # Step 5: Model Comparison
        print("\n[STEP 5] MODEL COMPARISON SUMMARY")
        print("="*70)
        self.print_comparison()
        
        # Step 6: Save artifacts
        print("\n[STEP 6] SAVING PIPELINE ARTIFACTS")
        print("-"*70)
        self.save_pipeline()
        
        # Final Summary
        print("\n" + "="*70)
        print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"PCA Components: {self.feature_engineer.pca.n_components_}")
        print(f"Training Samples: {len(self.X_train)}")
        print(f"Test Samples: {len(self.X_test)}")
        
        # Determine best model
        rf_score = rf_test_metrics['f1_score']
        ada_score = ada_test_metrics['f1_score']
        best_model = "Random Forest" if rf_score > ada_score else "AdaBoost"
        print(f"\n🏆 Best Model (by F1 Score): {best_model}")
        
        return self.all_results
    
    def print_comparison(self):
        """Print side-by-side comparison of both models"""
        print("\n📊 TEST SET METRICS COMPARISON")
        print("-"*70)
        print(f"{'Metric':<25} {'Random Forest':<20} {'AdaBoost':<20}")
        print("-"*70)
        
        rf_test = self.all_results['random_forest']['test_metrics']
        ada_test = self.all_results['adaboost']['test_metrics']
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
        
        for metric, name in zip(metrics, metric_names):
            rf_val = rf_test[metric]
            ada_val = ada_test[metric]
            
            # Highlight better score with ⭐
            rf_str = f"{rf_val:.4f} ⭐" if rf_val > ada_val else f"{rf_val:.4f}"
            ada_str = f"{ada_val:.4f} ⭐" if ada_val > rf_val else f"{ada_val:.4f}"
            
            print(f"{name:<25} {rf_str:<20} {ada_str:<20}")
        
        print("-"*70)
    
    def save_pipeline(self):
        """Save trained models and fitted transformers"""
        import pickle
        import os
        
        os.makedirs('models', exist_ok=True)
        
        # Save models
        self.rf_trainer.save('models/random_forest_model.pkl')
        self.ada_trainer.save('models/adaboost_model.pkl')
        
        # Save fitted transformers separately
        transformers = {
            'scaler': self.preprocessor.scaler,
            'label_encoders': self.preprocessor.label_encoders,
            'categorical_cols': self.preprocessor.categorical_cols,
            'numeric_cols': self.preprocessor.numeric_cols,
            'pca': self.feature_engineer.pca,
            'pca_features': self.feature_engineer.numeric_features
        }
        
        with open('models/transformers.pkl', 'wb') as f:
            pickle.dump(transformers, f)
        
        print("Models and transformers saved successfully!")
        print("  - Random Forest: models/random_forest_model.pkl")
        print("  - AdaBoost: models/adaboost_model.pkl")
        print("  - Transformers: models/transformers.pkl")
    
    @staticmethod
    def load_pipeline():
        """Load saved models"""
        rf_model = ModelTrainer.load('models/random_forest_model.pkl')
        ada_model = ModelTrainer.load('models/adaboost_model.pkl')
        return rf_model, ada_model
    
    def predict_new_data(self, new_data_path):
        """Make predictions on new data"""
        print("\nMaking predictions on new data...")
        
        # Load and preprocess
        df = pd.read_csv(new_data_path)
        X_preprocessed = self.preprocessor.transform(df)
        
        # Feature engineering
        X_final = self.feature_engineer.fit_transform(X_preprocessed)
        
        # Predict
        predictions = self.model_trainer.predict(X_final)
        probabilities = self.model_trainer.predict_proba(X_final)
        
        # Create results dataframe
        results = pd.DataFrame({
            'Prediction': self.preprocessor.target_encoder.inverse_transform(predictions),
            'Probability_No': probabilities[:, 0],
            'Probability_Yes': probabilities[:, 1]
        })
        
        return results


if __name__ == "__main__":
    # Configuration
    DATA_PATH = 'employee_attrition_data.csv'
    PCA_COMPONENTS = 0.95  # Retain 95% variance
    
    # Run pipeline - trains and evaluates BOTH models
    pipeline = MLPipeline(
        data_path=DATA_PATH,
        pca_components=PCA_COMPONENTS
    )
    
    results = pipeline.run()
    
    # Access results for each model
    # results['random_forest']['test_metrics']
    # results['adaboost']['test_metrics']
