# tools.py
import pandas as pd
import logging
from typing import Dict, Any, List, Optional
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

class DataTools:
    """Tools for performing computations on datasets."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def get_dataframe_from_session(self, session_data: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """Extract DataFrame from session data."""
        try:
            # Look for raw_data in the files
            if 'files' in session_data:
                for file_id, file_data in session_data['files'].items():
                    if 'content' in file_data and 'raw_data' in file_data['content']:
                        return file_data['content']['raw_data']
            return None
        except Exception as e:
            self.logger.error(f"Error extracting DataFrame: {e}")
            return None
    
    def calculate_summary_stats(self, df: pd.DataFrame, column: str) -> str:
        """Calculate summary statistics for a numeric column in clean format."""
        try:
            if not pd.api.types.is_numeric_dtype(df[column]):
                return f"❌ Column '{column}' is not numeric"
            
            stats = df[column].describe()
            total = float(df[column].sum())
            null_count = int(df[column].isnull().sum())
            
            result = f"📊 **Summary Statistics for '{column}'**\n"
            result += f"Count: {int(stats['count']):,}\n"
            result += f"Mean: {stats['mean']:,.2f}\n"
            result += f"Median: {stats['50%']:,.2f}\n"
            result += f"Min: {stats['min']:,.2f}\n"
            result += f"Max: {stats['max']:,.2f}\n"
            result += f"Total: {total:,.2f}\n"
            if null_count > 0:
                result += f"Null values: {null_count:,}\n"
            
            return result
        except Exception as e:
            return f"❌ Error calculating stats for {column}: {str(e)}"
    
    def calculate_total(self, df: pd.DataFrame, column: str) -> str:
        """Calculate total for a numeric column in clean format."""
        try:
            if not pd.api.types.is_numeric_dtype(df[column]):
                return f"❌ Column '{column}' is not numeric"
            
            total = float(df[column].sum())
            count = int(df[column].count())
            return f"💰 **Total {column}**: {total:,.2f} (from {count:,} records)"
        except Exception as e:
            return f"❌ Error calculating total for {column}: {str(e)}"
    
    def calculate_average(self, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Calculate average for a numeric column."""
        try:
            if not pd.api.types.is_numeric_dtype(df[column]):
                return {"error": f"Column '{column}' is not numeric"}
            
            avg = float(df[column].mean())
            return {"average": avg, "column": column}
        except Exception as e:
            return {"error": f"Error calculating average for {column}: {str(e)}"}
    
    def get_top_values(self, df: pd.DataFrame, column: str, count: int = 10) -> str:
        """Get top values by count for a column in clean format."""
        try:
            top_values = df[column].value_counts().head(count)
            
            result = f"🏆 **Top {count} Values in '{column}'**\n"
            for i, (value, freq) in enumerate(top_values.items(), 1):
                percentage = (freq / len(df)) * 100
                result += f"{i:2d}. {value}: {freq:,} ({percentage:.1f}%)\n"
            
            return result
        except Exception as e:
            return f"❌ Error getting top values for {column}: {str(e)}"
    
    def get_top_by_numeric(self, df: pd.DataFrame, group_column: str, value_column: str, count: int = 10) -> str:
        """Get top groups by sum of numeric column in clean format."""
        try:
            if not pd.api.types.is_numeric_dtype(df[value_column]):
                return f"❌ Column '{value_column}' is not numeric"
            
            grouped = df.groupby(group_column)[value_column].sum().sort_values(ascending=False).head(count)
            
            result = f"🏆 **Top {count} {group_column} by {value_column}**\n"
            for i, (group, total) in enumerate(grouped.items(), 1):
                result += f"{i:2d}. {group}: {total:,.2f}\n"
            
            return result
        except Exception as e:
            return f"❌ Error getting top groups: {str(e)}"
    
    def filter_data(self, df: pd.DataFrame, column: str, value: Any) -> Dict[str, Any]:
        """Filter data by column value."""
        try:
            filtered_df = df[df[column] == value]
            return {
                "filtered_count": len(filtered_df),
                "original_count": len(df),
                "column": column,
                "value": value,
                "sample_data": filtered_df.head(5).to_dict("records")
            }
        except Exception as e:
            return {"error": f"Error filtering data: {str(e)}"}
    
    def get_all_columns(self, df: pd.DataFrame) -> str:
        """Get all column names and basic info in a clean format."""
        try:
            result = f"📊 **Dataset Overview**\n"
            result += f"Total Columns: {len(df.columns)}\n"
            result += f"Total Rows: {len(df):,}\n\n"
            
            result += f"📋 **Column Names:**\n"
            for i, col in enumerate(df.columns, 1):
                data_type = str(df[col].dtype).replace('object', 'Text').replace('int64', 'Integer').replace('float64', 'Decimal').replace('datetime64[ns]', 'Date')
                null_count = int(df[col].isnull().sum())
                unique_count = int(df[col].nunique())
                
                result += f"{i:2d}. {col} ({data_type})"
                if null_count > 0:
                    result += f" - {null_count} nulls"
                result += f" - {unique_count:,} unique values\n"
            
            return result
        except Exception as e:
            return f"❌ Error getting columns: {str(e)}"

    def get_column_info(self, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Get detailed information about a specific column."""
        try:
            if column not in df.columns:
                return {"error": f"Column '{column}' not found in dataset"}
            
            col_info = {
                "name": column,
                "data_type": str(df[column].dtype),
                "total_count": len(df),
                "non_null_count": int(df[column].count()),
                "null_count": int(df[column].isnull().sum()),
                "unique_count": int(df[column].nunique())
            }
            
            if df[column].nunique() <= 20:
                col_info["unique_values"] = df[column].dropna().unique().tolist()
            else:
                col_info["sample_values"] = df[column].dropna().head(10).tolist()
            
            if pd.api.types.is_numeric_dtype(df[column]):
                col_info["numeric_stats"] = self.calculate_summary_stats(df, column)
            
            return col_info
        except Exception as e:
            return {"error": f"Error getting column info: {str(e)}"}
    
    def find_rows_by_value(self, df: pd.DataFrame, column: str, value: Any) -> Dict[str, Any]:
        """Find rows where column equals value."""
        try:
            matching_rows = df[df[column] == value]
            return {
                "found_count": len(matching_rows),
                "column": column,
                "search_value": value,
                "results": matching_rows.head(10).to_dict("records")
            }
        except Exception as e:
            return {"error": f"Error finding rows: {str(e)}"}
    
    def calculate_percentage(self, df: pd.DataFrame, column: str, value: Any) -> Dict[str, Any]:
        """Calculate percentage of rows where column equals value."""
        try:
            total_count = len(df)
            matching_count = len(df[df[column] == value])
            percentage = (matching_count / total_count) * 100 if total_count > 0 else 0
            
            return {
                "percentage": round(percentage, 2),
                "count": matching_count,
                "total": total_count,
                "column": column,
                "value": value
            }
        except Exception as e:
            return {"error": f"Error calculating percentage: {str(e)}"}
    
    def get_date_range(self, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Get date range for a date column."""
        try:
            # Try to convert to datetime
            df_temp = df.copy()
            df_temp[column] = pd.to_datetime(df_temp[column], errors='coerce')
            valid_dates = df_temp[column].dropna()
            
            if valid_dates.empty:
                return {"error": f"No valid dates found in column '{column}'"}
            
            return {
                "start_date": valid_dates.min().strftime('%Y-%m-%d'),
                "end_date": valid_dates.max().strftime('%Y-%m-%d'),
                "total_days": (valid_dates.max() - valid_dates.min()).days,
                "unique_dates": int(valid_dates.nunique()),
                "column": column
            }
        except Exception as e:
            return {"error": f"Error getting date range: {str(e)}"}
    
    def group_by_and_aggregate(self, df: pd.DataFrame, group_column: str, agg_column: str, operation: str = "sum") -> Dict[str, Any]:
        """Group by one column and aggregate another."""
        try:
            if not pd.api.types.is_numeric_dtype(df[agg_column]):
                return {"error": f"Column '{agg_column}' is not numeric"}
            
            if operation == "sum":
                result = df.groupby(group_column)[agg_column].sum()
            elif operation == "mean":
                result = df.groupby(group_column)[agg_column].mean()
            elif operation == "count":
                result = df.groupby(group_column)[agg_column].count()
            else:
                return {"error": f"Unsupported operation: {operation}"}
            
            return {
                "grouped_data": result.to_dict(),
                "group_column": group_column,
                "agg_column": agg_column,
                "operation": operation
            }
        except Exception as e:
            return {"error": f"Error grouping and aggregating: {str(e)}"}

# Create a global instance
data_tools = DataTools()
