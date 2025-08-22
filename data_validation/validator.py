import great_expectations as ge
import pandas as pd
import json
import os
import logging
from typing import Dict, Any, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataValidator:
    """Data validator using Great Expectations."""
    
    def __init__(self, expectations_path: str):
        """
        Initialize the data validator.
        
        Args:
            expectations_path: Path to the expectations JSON file
        """
        self.expectations_path = expectations_path
        self.expectations = self._load_expectations()
        
    def _load_expectations(self) -> Dict[str, Any]:
        """
        Load expectations from JSON file.
        
        Returns:
            Dictionary of expectations
        """
        try:
            with open(self.expectations_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading expectations: {e}")
            raise
            
    def validate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate a DataFrame against defined expectations.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Validation results
        """
        logger.info("Starting data validation")
        
        # Convert to Great Expectations DataFrame
        ge_df = ge.from_pandas(df)
        
        # Apply all expectations
        results = {}
        all_passed = True
        
        for expectation in self.expectations["expectations"]:
            expectation_type = expectation["expectation_type"]
            kwargs = {k: v for k, v in expectation.items() if k != "expectation_type"}
            
            # Apply the expectation
            method = getattr(ge_df, expectation_type)
            result = method(**kwargs)
            
            # Store the result
            results[expectation_type] = {
                "success": result.success,
                "details": result
            }
            
            if not result.success:
                all_passed = False
                logger.warning(f"Expectation failed: {expectation_type}")
        
        logger.info(f"Data validation {'succeeded' if all_passed else 'failed'}")
        return {
            "success": all_passed,
            "results": results
        }

def create_sample_expectations(output_path: str) -> None:
    """
    Create sample expectations JSON file.
    
    Args:
        output_path: Path to save the expectations JSON
    """
    sample_expectations = {
        "expectations": [
            {
                "expectation_type": "expect_table_row_count_to_be_between",
                "min_value": 10,
                "max_value": 1000000
            },
            {
                "expectation_type": "expect_table_columns_to_match_ordered_list",
                "column_list": ["feature1", "feature2", "feature3", "target"]
            },
            {
                "expectation_type": "expect_column_values_to_not_be_null",
                "column": "feature1"
            },
            {
                "expectation_type": "expect_column_values_to_be_between",
                "column": "feature1", 
                "min_value": -100,
                "max_value": 100
            }
        ]
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(sample_expectations, f, indent=2)
    
    logger.info(f"Created sample expectations at {output_path}")