import pandas as pd
import sqlalchemy
import logging
from sqlalchemy import create_engine, inspect
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PostgresClient:
    """Client for interacting with PostgreSQL database."""
    
    def __init__(self, connection_string: str):
        """
        Initialize the PostgreSQL client.
        
        Args:
            connection_string: SQLAlchemy connection string for PostgreSQL
        """
        self.engine = create_engine(connection_string)
        
    def store_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = 'replace', 
                         schema: Optional[str] = None, index: bool = False) -> None:
        """
        Store a DataFrame in PostgreSQL.
        
        Args:
            df: DataFrame to store
            table_name: Name of the target table
            if_exists: How to behave if the table already exists ('fail', 'replace', or 'append')
            schema: Optional database schema
            index: Whether to include DataFrame index as a column
        """
        logger.info(f"Storing {len(df)} records to table '{table_name}'")
        
        try:
            df.to_sql(
                name=table_name,
                con=self.engine,
                if_exists=if_exists,
                schema=schema,
                index=index
            )
            logger.info(f"Successfully stored data in table '{table_name}'")
        except Exception as e:
            logger.error(f"Error storing data: {e}")
            raise
            
    def read_table(self, table_name: str, schema: Optional[str] = None) -> pd.DataFrame:
        """
        Read data from a PostgreSQL table into a DataFrame.
        
        Args:
            table_name: Name of the table to read from
            schema: Optional database schema
            
        Returns:
            DataFrame containing the table data
        """
        try:
            query = f"SELECT * FROM {schema+'.' if schema else ''}{table_name}"
            df = pd.read_sql(query, self.engine)
            logger.info(f"Read {len(df)} records from table '{table_name}'")
            return df
        except Exception as e:
            logger.error(f"Error reading data: {e}")
            raise
            
    def table_exists(self, table_name: str, schema: Optional[str] = None) -> bool:
        """
        Check if a table exists in the database.
        
        Args:
            table_name: Name of the table to check
            schema: Optional database schema
            
        Returns:
            True if the table exists, False otherwise
        """
        inspector = inspect(self.engine)
        return inspector.has_table(table_name, schema=schema)