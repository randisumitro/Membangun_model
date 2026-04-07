#!/usr/bin/env python3
"""
Basic Titanic Model Training with MLflow Autologging
Author: Randi Sumitro
Project: Membangun Sistem Machine Learning - Dicoding

This script demonstrates basic model training with MLflow autologging
for the Titanic dataset.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import os
import pickle
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set MLflow tracking URI to DagsHub
MLFLOW_TRACKING_URI = "https://dagshub.com/randisumitro/MLflow-Randi-Sumitro.mlflow"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def load_data():
    """Load preprocessed Titanic dataset"""
    try:
        # Try to load from preprocessed data
        data_path = "../Eksperimen_SML_Randi-Sumitro/preprocessing/data_preprocessed/titanic_processed.csv"
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            logger.info(f"Loaded preprocessed data from: {data_path}")
        else:
            # Fallback to original dataset
            logger.warning("Preprocessed data not found, loading original dataset...")
            url = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
            df = pd.read_csv(url)
            
            # Basic preprocessing
            df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})
            df = df.fillna(df.median())
            
            # Scale features
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            feature_cols = ['Pclass', 'Sex', 'Age', 'Siblings/Spouses Aboard', 'Parents/Children Aboard', 'Fare']
            df[feature_cols] = scaler.fit_transform(df[feature_cols])
            
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def prepare_data(df):
    """Prepare features and target for training"""
    feature_columns = ['Pclass', 'Sex', 'Age', 'Siblings/Spouses Aboard', 'Parents/Children Aboard', 'Fare']
    target_column = 'Survived'
    
    X = df[feature_columns]
    y = df[target_column]
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")
    logger.info(f"Feature columns: {feature_columns}")
    
    return X, y, feature_columns

def calculate_metrics(y_true, y_pred):
    """Calculate classification metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }
    return metrics

def train_model(X_train, y_train, X_test, y_test):
    """Train RandomForest model with MLflow autologging"""
    # Enable MLflow autologging
    mlflow.sklearn.autolog(max_tuning_runs=None, log_input_examples=True, log_model_signatures=True)
    
    with mlflow.start_run(run_name="Titanic-Basic-Model", experiment_name="Titanic-Basic-Model") as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")
        
        # Initialize model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        # Train model
        logger.info("Training RandomForest model...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = calculate_metrics(y_train, y_pred_train)
        test_metrics = calculate_metrics(y_test, y_pred_test)
        
        # Log additional metrics manually
        mlflow.log_metrics({
            'train_accuracy': train_metrics['accuracy'],
            'train_precision': train_metrics['precision'],
            'train_recall': train_metrics['recall'],
            'train_f1_score': train_metrics['f1_score'],
            'test_accuracy': test_metrics['accuracy'],
            'test_precision': test_metrics['precision'],
            'test_recall': test_metrics['recall'],
            'test_f1_score': test_metrics['f1_score']
        })
        
        # Log model parameters manually
        mlflow.log_params({
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        })
        
        # Log feature importance
        feature_importance = dict(zip(X_train.columns, model.feature_importances_))
        mlflow.log_dict(feature_importance, "feature_importance.json")
        
        # Log classification report
        classification_rep = classification_report(y_test, y_pred_test, output_dict=True)
        mlflow.log_dict(classification_rep, "classification_report.json")
        
        # Print results
        logger.info("=" * 60)
        logger.info("TRAINING RESULTS")
        logger.info("=" * 60)
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
        logger.info("\nTraining Metrics:")
        for metric, value in train_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        logger.info("\nTest Metrics:")
        for metric, value in test_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        logger.info("\nFeature Importance:")
        for feature, importance in feature_importance.items():
            logger.info(f"  {feature}: {importance:.4f}")
        
        logger.info("=" * 60)
        
        return model, run.info.run_id

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("TITANIC MODEL TRAINING WITH MLFLOW AUTOLOGGING")
    logger.info("Author: Randi Sumitro")
    logger.info(f"Started at: {datetime.now()}")
    logger.info("=" * 60)
    
    try:
        # Load data
        df = load_data()
        
        # Prepare data
        X, y, feature_columns = prepare_data(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        logger.info(f"Training set shape: {X_train.shape}")
        logger.info(f"Test set shape: {X_test.shape}")
        
        # Train model
        model, run_id = train_model(X_train, y_train, X_test, y_test)
        
        # Save model locally
        os.makedirs('models', exist_ok=True)
        model_path = f'models/titanic_basic_model_{run_id}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved locally: {model_path}")
        
        # Print final summary
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"MLflow Run ID: {run_id}")
        logger.info(f"View results at: {MLFLOW_TRACKING_URI}")
        logger.info(f"Model saved: {model_path}")
        logger.info("=" * 60)
        
        return True
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n" + "="*60)
        print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Check MLflow dashboard for detailed results:")
        print(f"URL: {MLFLOW_TRACKING_URI}")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("MODEL TRAINING FAILED!")
        print("Check the logs for details")
        print("="*60)
