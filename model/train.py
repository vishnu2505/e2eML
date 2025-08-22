import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging
from typing import Dict, Tuple, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class XGBoostTrainer:
    """XGBoost model trainer with MLflow integration."""
    
    def __init__(self, 
                 feature_columns: List[str],
                 target_column: str,
                 mlflow_tracking_uri: str,
                 mlflow_experiment_name: str,
                 model_name: str = "my_model"):
        """
        Initialize the XGBoost trainer.
        
        Args:
            feature_columns: List of feature column names
            target_column: Target column name
            mlflow_tracking_uri: URI for MLflow tracking server
            mlflow_experiment_name: Name of MLflow experiment
            model_name: Name of the model
        """
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.model_name = model_name
        
        # Setup MLflow
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment_name)
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for training and testing.
        
        Args:
            df: DataFrame containing features and target
            
        Returns:
            X_train, X_test, y_train, y_test arrays
        """
        logger.info("Preparing data for training")
        
        # Extract features and target
        X = df[self.feature_columns]
        y = df[self.target_column]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        logger.info(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        return X_train, X_test, y_train, y_test
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              X_test: pd.DataFrame,
              y_test: pd.Series) -> Tuple[xgb.XGBClassifier, Dict[str, float]]:
        """
        Train XGBoost model with MLflow tracking.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            Trained model and evaluation metrics
        """
        logger.info("Training XGBoost model")
        
        with mlflow.start_run() as run:
            # Train model
            model = xgb.XGBClassifier(
                objective="binary:logistic",
                random_state=42
            )
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred)
            }
            
            # Log parameters
            mlflow.log_params(model.get_params())
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.xgboost.log_model(
                model,
                "model",
                registered_model_name=self.model_name
            )
            
            # Transition model to production
            client = mlflow.tracking.MlflowClient()
            
            # Get latest version
            latest_version = max([
                int(mv.version) for mv in client.search_model_versions(f"name='{self.model_name}'")
            ])
            
            # Transition to production
            client.transition_model_version_stage(
                name=self.model_name,
                version=latest_version,
                stage="Production"
            )
            
            logger.info(f"Model {self.model_name} version {latest_version} transitioned to Production")
            
            return model, metrics