import streamlit as st
import pandas as pd
import requests
import json
import os
import sys
import logging
import mlflow
from typing import Dict, Any, List

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MLflow settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def load_model():
    """Load the production model from MLflow"""
    try:
        # Get the latest production model
        model = mlflow.pyfunc.load_model(
            model_uri="models:/my_model/Production"
        )
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

def predict(features: Dict[str, float]) -> Dict[str, Any]:
    """Make predictions using the loaded model"""
    try:
        model = load_model()
        if model is None:
            return {"error": "Failed to load model"}
        
        # Convert features to DataFrame
        df = pd.DataFrame([features])
        
        # Make prediction
        prediction = model.predict(df)
        
        return {
            "prediction": prediction[0],
            "probability": None  # Add probability if your model supports it
        }
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        return {"error": str(e)}

def main():
    """Main Streamlit app function."""
    st.title("ML Model Prediction App")
    
    st.write("""
    ## Make Predictions
    Enter feature values and get predictions from the trained model.
    """)
    
    # Create form for input features
    with st.form("prediction_form"):
        # Sample features - adjust based on your actual model features
        feature1 = st.slider("Feature 1", min_value=-100.0, max_value=100.0, value=0.0)
        feature2 = st.slider("Feature 2", min_value=-100.0, max_value=100.0, value=0.0)
        feature3 = st.slider("Feature 3", min_value=-100.0, max_value=100.0, value=0.0)
        
        # Submit button
        submit_button = st.form_submit_button("Predict")
        
    # Make prediction when form is submitted
    if submit_button:
        # Create features dictionary
        features = {
            "feature1": feature1,
            "feature2": feature2,
            "feature3": feature3
        }
        
        # Get prediction
        result = predict(features)
        
        # Display results
        if "error" in result:
            st.error(f"Prediction failed: {result['error']}")
        else:
            st.success(f"Prediction: {result['prediction']}")
            
            if result['probability'] is not None:
                st.write(f"Probability: {result['probability']:.4f}")
                
                # Create a progress bar for probability
                st.progress(result['probability'])
                
                if result['probability'] > 0.7:
                    st.write("High confidence prediction!")
                elif result['probability'] > 0.4:
                    st.write("Medium confidence prediction.")
                else:
                    st.write("Low confidence prediction.")
    
    # Add information about the model
    st.write("""
    ## About the Model
    This model was trained using XGBoost for binary classification. 
    It uses three input features to predict the target variable.
    """)
    
    # Add a section about the data pipeline
    st.write("""
    ## Data Pipeline
    This application is part of an automated ML pipeline that:
    1. Pulls data from a public API
    2. Validates the data using Great Expectations
    3. Trains an XGBoost model and tracks it with MLflow
    4. Deploys the model for predictions
    5. Orchestrates the workflow with Airflow
    """)

if __name__ == "__main__":
    main()