import requests
import pandas as pd
import logging
from typing import Dict, Any, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ApiClient:
    """Client for fetching data from a public API."""
    
    def __init__(self, base_url: str):
        """
        Initialize the API client.
        
        Args:
            base_url: Base URL of the API
        """
        self.base_url = base_url
        
    def fetch_data(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        Fetch data from the API and return as a DataFrame.
        
        Args:
            endpoint: API endpoint to call
            params: Optional query parameters
            
        Returns:
            DataFrame containing the API response data
        """
        url = f"{self.base_url}/{endpoint}"
        logger.info(f"Fetching data from {url}")
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Convert to DataFrame - adjust based on actual API response structure
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict) and "results" in data:
                df = pd.DataFrame(data["results"])
            elif isinstance(data, dict) and "data" in data:
                df = pd.DataFrame(data["data"])
            else:
                df = pd.DataFrame([data])
                
            logger.info(f"Successfully fetched {len(df)} records")
            return df
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching data: {e}")
            raise