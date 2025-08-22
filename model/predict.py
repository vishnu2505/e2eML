import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
import logging
from typing import Dict, Any, List, Union

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class XGBoostPredictor:
    """XGBoost model predictor using MLflow."""
    
    def __init__(self, 
                 mlflow_tracking_uri: str,
                 model_uri: str,
                 feature_columns: List[str]):
        """
        Initialize the XGBoost predictor.
        
        Args:
            mlflow_tracking_uri: URI for MLflow tracking server
            model_uri: URI for the MLflow model
            feature_columns: List of feature column names
        """
        self.feature_columns = feature_columns
        
        # Setup MLflow
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        
        # Load model
        self.model = mlflow.xgboost.load_model(model_uri)
        logger.info(f"Loaded model from {model_uri}")
        
    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make predictions using the loaded model.
        
        Args:
            df: DataFrame containing features
            
        Returns:
            Dictionary with prediction results
        """
        logger.info(f"Making predictions for {len(df)} samples")
        
        # Extract features
        X = df[self.feature_columns].values
        
        # Create DMatrix
        dmatrix = xgb.DMatrix(X)
        
        # Make predictions
        y_pred_proba = self.model.predict(dmatrix)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        results = {
            'probabilities': y_pred_proba.tolist(),
            'predictions': y_pred.tolist()
        }
        
        logger.info("Predictions completed")
        return results
    
    def predict_single(self, features: Dict[str, Union[float, int]]) -> Dict[str, Any]:
        """
        Make a prediction for a single sample.
        
        Args:
            features: Dictionary with feature names and values
            
        Returns:
            Dictionary with prediction result
        """
        # Create a DataFrame from the features dictionary
        df = pd.DataFrame([features])
        
        # Ensure all required features are present
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
        
        # Make prediction
        result = self.predict(df)
        
        # Return first (and only) prediction
        return {
            'probability': result['probabilities'][0],
            'prediction': result['predictions'][0]
        }