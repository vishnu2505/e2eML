# ML Pipeline Project

An end-to-end machine learning pipeline project with data ingestion, validation, model training, deployment, and containerization.

## Features

- Data ingestion from public API
- PostgreSQL database for data storage
- Data validation with Great Expectations
- XGBoost model training with MLflow tracking
- Streamlit web application for predictions
- Airflow for workflow orchestration
- Docker Compose for containerization

## Project Structure

```
ml_pipeline_project/
├── airflow/
│   ├── dags/
│   │   └── ml_pipeline_dag.py  # Airflow DAG for orchestration
│   └── Dockerfile              # Airflow Docker configuration
├── data_ingestion/
│   ├── __init__.py
│   ├── api_client.py           # Client for API data fetching
│   └── db_client.py            # Client for PostgreSQL interaction
├── data_validation/
│   ├── __init__.py
│   ├── expectations/
│   │   └── data_expectations.json  # Great Expectations configuration
│   └── validator.py            # Data validation logic
├── model/
│   ├── __init__.py
│   ├── train.py                # XGBoost model training
│   └── predict.py              # Model prediction logic
├── streamlit_app/
│   ├── __init__.py
│   └── app.py                  # Streamlit web application
├── streamlit/
│   └── Dockerfile              # Streamlit Docker configuration
├── docker-compose.yml          # Docker Compose configuration
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Prerequisites

- Docker and Docker Compose
- Git (for cloning the repository)

## Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/ml_pipeline_project.git
   cd ml_pipeline_project
   ```

2. Create empty directories if they don't exist:
   ```bash
   mkdir -p airflow/dags data_ingestion data_validation/expectations model streamlit_app
   ```

3. Create all the files with the content provided in this README:
   - Copy the code for each file into the corresponding file in the project structure

4. Configure the API endpoint:
   - Edit `docker-compose.yml` to update the `API_BASE_URL` and `API_ENDPOINT` environment variables to point to your actual API

5. Start the containers:
   ```bash
   docker-compose up -d
   ```

6. Initialize Airflow (first time only):
   ```bash
   docker-compose exec airflow-webserver airflow db init
   docker-compose exec airflow-webserver airflow users create \
     --username admin \
     --firstname Admin \
     --lastname User \
     --role Admin \
     --email kasun61@gmail.com \
     --password admin
   ```

## Usage

### Accessing the Services

- **Airflow**: http://localhost:8080 (username: admin, password: admin)
- **MLflow**: http://localhost:5000
- **Streamlit App**: http://localhost:8501

### Running the Pipeline

1. In the Airflow web interface, activate the `ml_pipeline` DAG
2. The pipeline will run according to the schedule (daily by default)
3. To trigger a manual run, click the "Play" button next to the DAG

### Components

#### 1. Data Ingestion
- Fetches data from the configured API
- Stores raw data in PostgreSQL database

#### 2. Data Validation
- Validates data against predefined expectations
- Ensures data quality and consistency

#### 3. Model Training
- Trains an XGBoost classifier on the validated data
- Logs model and metrics to MLflow

#### 4. Streamlit Application
- Provides a user interface for making predictions
- Connects to the MLflow model endpoint

### Customization

#### Changing the API Source
1. Update the `API_BASE_URL` and `API_ENDPOINT` environment variables in `docker-compose.yml`
2. Modify `api_client.py` to handle the specific API response format

#### Updating Data Expectations
1. Edit `data_validation/expectations/data_expectations.json` to add or modify validation rules
2. Restart the pipeline to apply new validation rules

#### Modifying the Model
1. Update the model parameters in `model/train.py`
2. Add or remove features by updating `FEATURE_COLUMNS` in `airflow/dags/ml_pipeline_dag.py`

#### Changing the Schedule
1. Modify the `schedule_interval` parameter in the DAG definition in `airflow/dags/ml_pipeline_dag.py`

## Troubleshooting

### Common Issues

1. **Database connection errors**:
   - Ensure PostgreSQL is running: `docker-compose ps postgres`
   - Check the connection string in `docker-compose.yml`

2. **API connectivity issues**:
   - Verify the API is accessible from within the Docker network
   - Check API credentials if required

3. **Airflow task failures**:
   - Check the task logs in the Airflow web interface
   - Ensure all dependencies are correctly installed

4. **MLflow connection issues**:
   - Verify MLflow is running: `docker-compose ps mlflow`
   - Check the MLflow tracking URI in environment variables

## License

This project is licensed under the MIT License - see the LICENSE file for details.