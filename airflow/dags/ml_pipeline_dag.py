from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.utils.dates import days_ago
import os
import sys
import logging
import pandas as pd
from datetime import datetime, timedelta

# Add project root to path for imports
sys.path.append('/opt/airflow/app')

# Import local modules
from data_ingestion.api_client import ApiClient
from data_ingestion.db_client import PostgresClient
from data_validation.validator import DataValidator
from model.train import XGBoostTrainer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default arguments for DAG
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define environment variables and constants
API_BASE_URL = os.getenv('API_BASE_URL', 'https://api.openweathermap.org/data/2.5/roadrisk?appid=<YOUR_API_KEY>')
API_ENDPOINT = os.getenv('API_ENDPOINT', 'data')
DB_CONNECTION = os.getenv('POSTGRES_CONNECTION', 
                          'postgresql://postgres:postgres@postgres:5432/ml_pipeline')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
MLFLOW_EXPERIMENT_NAME = os.getenv('MLFLOW_EXPERIMENT_NAME', 'xgboost-classification')
DATA_TABLE = 'raw_data'
VALIDATED_DATA_TABLE = 'validated_data'
FEATURE_COLUMNS = ['feature1', 'feature2', 'feature3']
TARGET_COLUMN = 'target'
EXPECTATIONS_PATH = '/opt/airflow/app/data_validation/expectations/data_expectations.json'

# Define Python functions for tasks
def fetch_and_store_data(**context):
    """
    Fetch data from API and store in Postgres.
    """
    logger.info("Starting data ingestion task")
    
    # Initialize API client
    api_client = ApiClient(base_url=API_BASE_URL)
    
    # Fetch data
    df = api_client.fetch_data(endpoint=API_ENDPOINT)
    
    # Initialize DB client and store data
    db_client = PostgresClient(connection_string=DB_CONNECTION)
    db_client.store_dataframe(df, table_name=DATA_TABLE)
    
    logger.info(f"Stored {len(df)} records in {DATA_TABLE}")
    
    # Push an XCom telling downstream tasks the table name
    context['ti'].xcom_push(key='data_table', value=DATA_TABLE)
    
    return True

def validate_data(**context):
    """
    Validate data using Great Expectations.
    """
    logger.info("Starting data validation task")
    
    # Get table name from XCom
    data_table = context['ti'].xcom_pull(key='data_table', task_ids='fetch_and_store_data')
    
    # Initialize DB client and load data
    db_client = PostgresClient(connection_string=DB_CONNECTION)
    df = db_client.read_table(table_name=data_table)
    
    # Initialize validator
    validator = DataValidator(expectations_path=EXPECTATIONS_PATH)
    
    # Validate data
    validation_result = validator.validate(df)
    
    if validation_result['success']:
        logger.info("Data validation passed")
        
        # Store validated data
        db_client.store_dataframe(df, table_name=VALIDATED_DATA_TABLE)
        
        # Push XCom for downstream tasks
        context['ti'].xcom_push(key='validated_data_table', value=VALIDATED_DATA_TABLE)
        context['ti'].xcom_push(key='validation_success', value=True)
    else:
        logger.error("Data validation failed")
        context['ti'].xcom_push(key='validation_success', value=False)
        raise ValueError("Data validation failed")
    
    return validation_result['success']

def train_model(**context):
    """
    Train XGBoost model and log to MLflow.
    """
    logger.info("Starting model training task")
    
    # Check if validation was successful
    validation_success = context['ti'].xcom_pull(key='validation_success', task_ids='validate_data')
    
    if not validation_success:
        logger.error("Skipping model training due to failed validation")
        return False
    
    # Get validated data table name from XCom
    validated_data_table = context['ti'].xcom_pull(
        key='validated_data_table', task_ids='validate_data'
    )
    
    # Load data from PostgreSQL
    db_client = PostgresClient(connection_string=DB_CONNECTION)
    df = db_client.read_table(table_name=validated_data_table)
    
    # Initialize trainer
    trainer = XGBoostTrainer(
        feature_columns=FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        mlflow_tracking_uri=MLFLOW_TRACKING_URI,
        mlflow_experiment_name=MLFLOW_EXPERIMENT_NAME
    )
    
    # Prepare data
    X_train, X_test, y_train, y_test = trainer.prepare_data(df)
    
    # Train model
    model, metrics = trainer.train(X_train, y_train, X_test, y_test)
    
    # Log metrics to XCom
    for metric_name, metric_value in metrics.items():
        context['ti'].xcom_push(key=f'metric_{metric_name}', value=metric_value)
    
    logger.info(f"Model training completed with metrics: {metrics}")
    return True

# Create DAG
dag = DAG(
    'ml_pipeline',
    default_args=default_args,
    description='End-to-end ML pipeline with data ingestion, validation, and model training',
    schedule_interval=timedelta(days=1),
    start_date=days_ago(1),
    catchup=False,
    tags=['ml', 'xgboost', 'pipeline'],
)

# Define tasks
create_tables = PostgresOperator(
    task_id='create_tables',
    postgres_conn_id='postgres_default',
    sql="""
    CREATE TABLE IF NOT EXISTS raw_data (
        id SERIAL PRIMARY KEY,
        feature1 FLOAT,
        feature2 FLOAT,
        feature3 FLOAT,
        target INT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE TABLE IF NOT EXISTS validated_data (
        id SERIAL PRIMARY KEY,
        feature1 FLOAT,
        feature2 FLOAT,
        feature3 FLOAT,
        target INT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """,
    dag=dag,
)

fetch_and_store_task = PythonOperator(
    task_id='fetch_and_store_data',
    python_callable=fetch_and_store_data,
    provide_context=True,
    dag=dag,
)

validate_data_task = PythonOperator(
    task_id='validate_data',
    python_callable=validate_data,
    provide_context=True,
    dag=dag,
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    provide_context=True,
    dag=dag,
)

# Define task dependencies
create_tables >> fetch_and_store_task >> validate_data_task >> train_model_task