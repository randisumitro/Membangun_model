#!/usr/bin/env python3
"""
Advanced Titanic Model Training with Hyperparameter Tuning and Manual MLflow Logging
Author: Randi Sumitro
Project: Membangun Sistem Machine Learning - Dicoding

This script demonstrates advanced model training with hyperparameter tuning,
manual logging, and additional artifacts for MLflow.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import json
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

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

def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive classification metrics"""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }
    
    # Add AUC if probabilities are available
    if y_pred_proba is not None:
        metrics['auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
    
    return metrics

def create_confusion_matrix_plot(y_true, y_pred, save_path='confusion_matrix.png'):
    """Create and save confusion matrix plot"""
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Survived', 'Survived'],
                yticklabels=['Not Survived', 'Survived'])
    plt.title('Confusion Matrix - Titanic Dataset')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")
    return save_path

def create_feature_importance_plot(model, feature_names, save_path='feature_importance.png'):
    """Create and save feature importance plot"""
    plt.figure(figsize=(10, 6))
    feature_importance = model.feature_importances_
    sorted_idx = np.argsort(feature_importance)
    
    plt.barh(range(len(feature_importance)), feature_importance[sorted_idx])
    plt.yticks(range(len(feature_importance)), np.array(feature_names)[sorted_idx])
    plt.xlabel('Feature Importance')
    plt.title('Feature Importance - Titanic Dataset')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Feature importance saved: {save_path}")
    return save_path

def create_roc_curve_plot(y_true, y_pred_proba, save_path='roc_curve.png'):
    """Create and save ROC curve plot"""
    from sklearn.metrics import roc_curve
    
    plt.figure(figsize=(8, 6))
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
    auc = roc_auc_score(y_true, y_pred_proba[:, 1])
    
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Titanic Dataset')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"ROC curve saved: {save_path}")
    return save_path

def train_advanced_model(X_train, y_train, X_test, y_test, feature_columns):
    """Train advanced RandomForest model with hyperparameter tuning"""
    
    with mlflow.start_run(run_name="Titanic-Advanced-Model", experiment_name="Titanic-Advanced-Model") as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")
        
        # Define hyperparameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        # Initialize model
        rf = RandomForestClassifier(random_state=42)
        
        # Grid search with cross-validation
        logger.info("Starting hyperparameter tuning...")
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit grid search
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        
        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best CV score: {best_score:.4f}")
        
        # Make predictions
        y_pred_train = best_model.predict(X_train)
        y_pred_test = best_model.predict(X_test)
        y_pred_proba_test = best_model.predict_proba(X_test)
        
        # Calculate metrics
        train_metrics = calculate_metrics(y_train, y_pred_train)
        test_metrics = calculate_metrics(y_test, y_pred_test, y_pred_proba_test)
        
        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
        
        # Log parameters
        mlflow.log_params(best_params)
        mlflow.log_param('model_type', 'RandomForest')
        mlflow.log_param('random_state', 42)
        
        # Log metrics
        mlflow.log_metrics({
            'train_accuracy': train_metrics['accuracy'],
            'train_precision': train_metrics['precision'],
            'train_recall': train_metrics['recall'],
            'train_f1_score': train_metrics['f1_score'],
            'test_accuracy': test_metrics['accuracy'],
            'test_precision': test_metrics['precision'],
            'test_recall': test_metrics['recall'],
            'test_f1_score': test_metrics['f1_score'],
            'test_auc': test_metrics['auc'],
            'best_cv_score': best_score,
            'cv_score_mean': cv_scores.mean(),
            'cv_score_std': cv_scores.std()
        })
        
        # Create artifacts directory
        artifacts_dir = 'artifacts'
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Create and log confusion matrix
        cm_path = create_confusion_matrix_plot(y_test, y_pred_test, 
                                              os.path.join(artifacts_dir, 'confusion_matrix.png'))
        mlflow.log_artifact(cm_path, artifact_path='plots')
        
        # Create and log feature importance
        fi_path = create_feature_importance_plot(best_model, feature_columns,
                                               os.path.join(artifacts_dir, 'feature_importance.png'))
        mlflow.log_artifact(fi_path, artifact_path='plots')
        
        # Create and log ROC curve
        roc_path = create_roc_curve_plot(y_test, y_pred_proba_test,
                                        os.path.join(artifacts_dir, 'roc_curve.png'))
        mlflow.log_artifact(roc_path, artifact_path='plots')
        
        # Log feature importance as JSON
        feature_importance = dict(zip(feature_columns, best_model.feature_importances_))
        mlflow.log_dict(feature_importance, "feature_importance.json")
        
        # Log classification report
        classification_rep = classification_report(y_test, y_pred_test, output_dict=True)
        mlflow.log_dict(classification_rep, "classification_report.json")
        
        # Log model metadata
        model_metadata = {
            'model_type': 'RandomForest',
            'dataset': 'Titanic',
            'author': 'Randi Sumitro',
            'created_at': datetime.now().isoformat(),
            'best_parameters': best_params,
            'feature_columns': feature_columns,
            'target_column': 'Survived',
            'total_samples': len(X_train) + len(X_test),
            'training_samples': len(X_train),
            'test_samples': len(X_test)
        }
        mlflow.log_dict(model_metadata, "model_metadata.json")
        
        # Log the model
        mlflow.sklearn.log_model(best_model, "model", 
                                registered_model_name="titanic-model")
        
        # Print results
        logger.info("=" * 60)
        logger.info("ADVANCED MODEL TRAINING RESULTS")
        logger.info("=" * 60)
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
        logger.info(f"\nBest Parameters:")
        for param, value in best_params.items():
            logger.info(f"  {param}: {value}")
        
        logger.info(f"\nCross-Validation Score: {best_score:.4f} ± {cv_scores.std():.4f}")
        
        logger.info("\nTest Metrics:")
        for metric, value in test_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        logger.info("\nFeature Importance:")
        for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {feature}: {importance:.4f}")
        
        logger.info("=" * 60)
        
        return best_model, run.info.run_id

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("ADVANCED TITANIC MODEL TRAINING WITH HYPERPARAMETER TUNING")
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
        
        # Train advanced model
        model, run_id = train_advanced_model(X_train, y_train, X_test, y_test, feature_columns)
        
        # Save model locally
        os.makedirs('models', exist_ok=True)
        model_path = f'models/titanic_advanced_model_{run_id}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved locally: {model_path}")
        
        # Print final summary
        logger.info("=" * 60)
        logger.info("ADVANCED TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"MLflow Run ID: {run_id}")
        logger.info(f"View results at: {MLFLOW_TRACKING_URI}")
        logger.info(f"Model saved: {model_path}")
        logger.info(f"Artifacts saved in: artifacts/")
        logger.info("=" * 60)
        
        return True
        
    except Exception as e:
        logger.error(f"Advanced training pipeline failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n" + "="*60)
        print("ADVANCED MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Check MLflow dashboard for detailed results:")
        print(f"URL: {MLFLOW_TRACKING_URI}")
        print("\nArtifacts created:")
        print("- confusion_matrix.png")
        print("- feature_importance.png")
        print("- roc_curve.png")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("ADVANCED MODEL TRAINING FAILED!")
        print("Check the logs for details")
        print("="*60)
