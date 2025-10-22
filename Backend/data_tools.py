# data_tools.py
import pandas as pd
import numpy as np
import logging
from typing import Any, Dict, List, Optional, Union
from file_parser import FileParser

logger = logging.getLogger(__name__)

class DataProcessingTools:
    """🎯 ESSENTIAL COMPUTATIONS - All data processing functions live here"""
    
    def __init__(self, file_parser: FileParser):
        self.file_parser = file_parser

    # ==================== CORE STATISTICS ====================
    
    def get_basic_statistics(self, file_id: str, column_name: str = None) -> Dict[str, Any]:
        """
        Get comprehensive statistics for a column or entire dataset.
        
        Args:
            file_id: ID of the uploaded file
            column_name: Specific column to analyze (optional for dataset overview)
            
        Returns:
            Dict with statistical summary
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            if column_name:
                if column_name not in df.columns:
                    return {"error": f"Column '{column_name}' not found. Available: {df.columns.tolist()}"}
                
                col_data = df[column_name]
                
                if pd.api.types.is_numeric_dtype(col_data):
                    return {
                        "column": column_name,
                        "data_type": "numeric",
                        "statistics": {
                            "count": int(col_data.count()),
                            "mean": float(col_data.mean()),
                            "std": float(col_data.std()),
                            "min": float(col_data.min()),
                            "max": float(col_data.max()),
                            "median": float(col_data.median()),
                            "q1": float(col_data.quantile(0.25)),
                            "q3": float(col_data.quantile(0.75)),
                            "null_count": int(col_data.isnull().sum()),
                            "unique_count": int(col_data.nunique()),
                            "zeros_count": int((col_data == 0).sum())
                        }
                    }
                else:
                    # Text/Categorical statistics
                    value_counts = col_data.value_counts()
                    return {
                        "column": column_name,
                        "data_type": "categorical",
                        "statistics": {
                            "count": int(col_data.count()),
                            "null_count": int(col_data.isnull().sum()),
                            "unique_count": int(col_data.nunique()),
                            "most_common": value_counts.head(5).to_dict(),
                            "least_common": value_counts.tail(5).to_dict()
                        }
                    }
            else:
                # Dataset overview
                return {
                    "dataset_overview": {
                        "total_rows": len(df),
                        "total_columns": len(df.columns),
                        "columns": df.columns.tolist(),
                        "data_types": {col: str(df[col].dtype) for col in df.columns},
                        "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
                        "total_null_values": int(df.isnull().sum().sum())
                    }
                }
                
        except Exception as e:
            logger.error(f"Error in get_basic_statistics: {e}")
            return {"error": f"Failed to compute statistics: {str(e)}"}

    def get_missing_values(self, file_id: str) -> Dict[str, Any]:
        """
        Analyze missing values in the dataset.
        
        Args:
            file_id: ID of the uploaded file
            
        Returns:
            Dict with missing value analysis
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            missing_analysis = {}
            for col in df.columns:
                null_count = df[col].isnull().sum()
                missing_analysis[col] = {
                    "null_count": int(null_count),
                    "null_percentage": f"{(null_count / len(df)) * 100:.2f}%",
                    "non_null_count": int(df[col].count())
                }
            
            return {
                "missing_values_analysis": missing_analysis,
                "summary": {
                    "total_null_values": int(df.isnull().sum().sum()),
                    "total_cells": len(df) * len(df.columns),
                    "completeness_percentage": f"{((1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100):.2f}%"
                }
            }
        except Exception as e:
            logger.error(f"Error in get_missing_values: {e}")
            return {"error": f"Failed to analyze missing values: {str(e)}"}

    # ==================== AGGREGATION & GROUPING ====================
    
    def aggregate_data(self, file_id: str, group_by: str, metrics: List[str], 
                      operations: List[str] = None) -> Dict[str, Any]:
        """
        Aggregate data by specified columns.
        
        Args:
            file_id: ID of the uploaded file
            group_by: Column to group by
            metrics: List of columns to aggregate
            operations: List of aggregation operations (default: ['sum', 'mean', 'count'])
            
        Returns:
            Dict with aggregation results
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            # Validate inputs
            if group_by not in df.columns:
                return {"error": f"Group by column '{group_by}' not found. Available: {df.columns.tolist()}"}
            
            invalid_metrics = [m for m in metrics if m not in df.columns]
            if invalid_metrics:
                return {"error": f"Metric columns not found: {invalid_metrics}. Available: {df.columns.tolist()}"}
            
            # Default operations
            if operations is None:
                operations = ['sum', 'mean', 'count']
            
            # Perform aggregation
            aggregation_result = df.groupby(group_by)[metrics].agg(operations).round(2)
            
            return {
                "aggregation_results": {
                    "grouped_by": group_by,
                    "metrics": metrics,
                    "operations": operations,
                    "group_count": len(aggregation_result),
                    "data": aggregation_result.to_dict(),
                    "summary_stats": {
                        "total_groups": len(aggregation_result),
                        "columns_aggregated": metrics,
                        "operations_performed": operations
                    }
                }
            }
        except Exception as e:
            logger.error(f"Error in aggregate_data: {e}")
            return {"error": f"Aggregation failed: {str(e)}"}

    def calculate_totals(self, file_id: str, value_columns: List[str] = None) -> Dict[str, Any]:
        """
        Calculate totals for numeric columns.
        
        Args:
            file_id: ID of the uploaded file
            value_columns: List of columns to sum (if None, sums all numeric columns)
            
        Returns:
            Dict with total calculations
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            if value_columns is None:
                value_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
            
            invalid_columns = [col for col in value_columns if col not in df.columns]
            if invalid_columns:
                return {"error": f"Columns not found: {invalid_columns}. Available: {df.columns.tolist()}"}
            
            totals = {}
            for col in value_columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    totals[col] = {
                        "total": float(df[col].sum()),
                        "non_null_count": int(df[col].count()),
                        "null_count": int(df[col].isnull().sum())
                    }
            
            return {
                "totals_calculation": {
                    "columns_analyzed": value_columns,
                    "results": totals,
                    "grand_total": sum([v["total"] for v in totals.values()])
                }
            }
        except Exception as e:
            logger.error(f"Error in calculate_totals: {e}")
            return {"error": f"Total calculation failed: {str(e)}"}

    # ==================== FILTERING & SEARCH ====================
    
    def filter_data(self, file_id: str, conditions: Dict[str, Any]) -> Dict[str, Any]:
        """
        Filter data based on conditions.
        
        Args:
            file_id: ID of the uploaded file
            conditions: Dict of column -> value conditions
                        Supports: exact match, greater/less than, contains text
            
        Returns:
            Dict with filtered results
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            # Build filter mask
            mask = pd.Series(True, index=df.index)
            
            for column, condition in conditions.items():
                if column not in df.columns:
                    return {"error": f"Column '{column}' not found. Available: {df.columns.tolist()}"}
                
                if isinstance(condition, dict):
                    # Advanced conditions: {"gt": 100}, {"lt": 50}, {"contains": "text"}
                    if 'gt' in condition and pd.api.types.is_numeric_dtype(df[column]):
                        mask = mask & (df[column] > condition['gt'])
                    if 'lt' in condition and pd.api.types.is_numeric_dtype(df[column]):
                        mask = mask & (df[column] < condition['lt'])
                    if 'contains' in condition:
                        mask = mask & (df[column].astype(str).str.contains(condition['contains'], case=False, na=False))
                else:
                    # Exact match
                    if pd.api.types.is_numeric_dtype(df[column]):
                        mask = mask & (df[column] == condition)
                    else:
                        mask = mask & (df[column].astype(str).str.lower() == str(condition).lower())
            
            filtered_df = df[mask]
            
            return {
                "filter_results": {
                    "conditions_applied": conditions,
                    "matching_rows": len(filtered_df),
                    "total_original_rows": len(df),
                    "filter_percentage": f"{(len(filtered_df) / len(df)) * 100:.2f}%",
                    "data": filtered_df.head(100).fillna('').to_dict("records")  # Limit results
                }
            }
        except Exception as e:
            logger.error(f"Error in filter_data: {e}")
            return {"error": f"Filtering failed: {str(e)}"}

    def search_text_data(self, file_id: str, search_term: str, columns: List[str] = None) -> Dict[str, Any]:
        """
        Search for text in specified columns.
        
        Args:
            file_id: ID of the uploaded file
            search_term: Text to search for
            columns: Columns to search in (if None, searches all text columns)
            
        Returns:
            Dict with search results
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            if columns is None:
                columns = [col for col in df.columns if df[col].dtype == 'object']
            else:
                invalid_columns = [col for col in columns if col not in df.columns]
                if invalid_columns:
                    return {"error": f"Columns not found: {invalid_columns}. Available: {df.columns.tolist()}"}
            
            # Search in text columns
            mask = pd.Series(False, index=df.index)
            searched_columns = []
            
            for col in columns:
                if df[col].dtype == 'object':
                    mask = mask | df[col].astype(str).str.contains(search_term, case=False, na=False)
                    searched_columns.append(col)
            
            results = df[mask]
            
            return {
                "search_results": {
                    "search_term": search_term,
                    "searched_columns": searched_columns,
                    "matching_rows": len(results),
                    "total_rows_searched": len(df),
                    "match_percentage": f"{(len(results) / len(df)) * 100:.2f}%",
                    "data": results.head(50).fillna('').to_dict("records")
                }
            }
        except Exception as e:
            logger.error(f"Error in search_text_data: {e}")
            return {"error": f"Search failed: {str(e)}"}

    # ==================== RANKING & TOP-N ANALYSIS ====================
    
    def get_top_values(self, file_id: str, value_column: str, n: int = 10, 
                      order: str = "desc") -> Dict[str, Any]:
        """
        Get top N values by specified column.
        
        Args:
            file_id: ID of the uploaded file
            value_column: Column to rank by
            n: Number of top values to return
            order: "desc" for highest, "asc" for lowest
            
        Returns:
            Dict with top values
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            if value_column not in df.columns:
                return {"error": f"Column '{value_column}' not found. Available: {df.columns.tolist()}"}
            
            if not pd.api.types.is_numeric_dtype(df[value_column]):
                return {"error": f"Column '{value_column}' is not numeric. It has dtype: {df[value_column].dtype}"}
            
            if order == "desc":
                top_values = df.nlargest(n, value_column)
            else:
                top_values = df.nsmallest(n, value_column)
            
            return {
                "top_values": {
                    "column": value_column,
                    "order": order,
                    "count": n,
                    "total_possible": len(df),
                    "data": top_values.fillna('').to_dict("records"),
                    "value_range": {
                        "min_in_selection": float(top_values[value_column].min()),
                        "max_in_selection": float(top_values[value_column].max()),
                        "average_in_selection": float(top_values[value_column].mean())
                    }
                }
            }
        except Exception as e:
            logger.error(f"Error in get_top_values: {e}")
            return {"error": f"Failed to get top values: {str(e)}"}

    def get_value_counts(self, file_id: str, column_name: str, top_n: int = 20) -> Dict[str, Any]:
        """
        Get frequency counts for a column.
        
        Args:
            file_id: ID of the uploaded file
            column_name: Column to analyze
            top_n: Number of top values to return
            
        Returns:
            Dict with value frequency analysis
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            if column_name not in df.columns:
                return {"error": f"Column '{column_name}' not found. Available: {df.columns.tolist()}"}
            
            value_counts = df[column_name].value_counts()
            total_count = value_counts.sum()
            
            top_values = value_counts.head(top_n)
            bottom_values = value_counts.tail(min(5, len(value_counts)))
            
            return {
                "value_counts_analysis": {
                    "column": column_name,
                    "total_unique_values": len(value_counts),
                    "most_common_values": top_values.to_dict(),
                    "least_common_values": bottom_values.to_dict(),
                    "value_distribution": {
                        "top_value_percentage": f"{(top_values.iloc[0] / total_count) * 100:.2f}%",
                        "top_5_percentage": f"{(top_values.head(5).sum() / total_count) * 100:.2f}%",
                        "coverage_80_percent": f"{(value_counts[value_counts.cumsum() <= total_count * 0.8].count())} values"
                    }
                }
            }
        except Exception as e:
            logger.error(f"Error in get_value_counts: {e}")
            return {"error": f"Value count analysis failed: {str(e)}"}

    # ==================== DATA QUALITY & VALIDATION ====================
    
    def validate_data_quality(self, file_id: str) -> Dict[str, Any]:
        """
        Comprehensive data quality assessment.
        
        Args:
            file_id: ID of the uploaded file
            
        Returns:
            Dict with data quality metrics
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            quality_metrics = {}
            
            for col in df.columns:
                col_data = df[col]
                quality_metrics[col] = {
                    "data_type": str(col_data.dtype),
                    "total_count": len(col_data),
                    "non_null_count": int(col_data.count()),
                    "null_count": int(col_data.isnull().sum()),
                    "null_percentage": f"{(col_data.isnull().sum() / len(col_data)) * 100:.2f}%",
                    "unique_count": int(col_data.nunique()),
                    "duplicate_percentage": f"{((len(col_data) - col_data.nunique()) / len(col_data)) * 100:.2f}%"
                }
                
                # Numeric-specific metrics
                if pd.api.types.is_numeric_dtype(col_data):
                    quality_metrics[col].update({
                        "zero_count": int((col_data == 0).sum()),
                        "negative_count": int((col_data < 0).sum()),
                        "outlier_count": self._detect_outliers_iqr(col_data)
                    })
            
            return {
                "data_quality_report": {
                    "overall_metrics": {
                        "total_rows": len(df),
                        "total_columns": len(df.columns),
                        "overall_completeness": f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.2f}%",
                        "columns_with_nulls": [col for col in df.columns if df[col].isnull().sum() > 0],
                        "high_cardinality_columns": [col for col in df.columns if df[col].nunique() > len(df) * 0.5]
                    },
                    "column_details": quality_metrics
                }
            }
        except Exception as e:
            logger.error(f"Error in validate_data_quality: {e}")
            return {"error": f"Data quality validation failed: {str(e)}"}

    def _detect_outliers_iqr(self, series: pd.Series) -> int:
        """Helper method to detect outliers using IQR method."""
        try:
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return int(((series < lower_bound) | (series > upper_bound)).sum())
        except:
            return 0

    # ==================== UTILITY METHODS ====================
    
    def list_available_columns(self, file_id: str) -> Dict[str, Any]:
        """
        Get detailed information about all columns in the dataset.
        
        Args:
            file_id: ID of the uploaded file
            
        Returns:
            Dict with column information
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            
            columns_info = {}
            for col in df.columns:
                col_data = df[col]
                columns_info[col] = {
                    "data_type": str(col_data.dtype),
                    "non_null_count": int(col_data.count()),
                    "null_count": int(col_data.isnull().sum()),
                    "unique_count": int(col_data.nunique()),
                    "sample_values": col_data.dropna().head(5).tolist() if col_data.dtype == 'object' else None
                }
            
            return {
                "columns_information": columns_info,
                "summary": {
                    "total_columns": len(df.columns),
                    "numeric_columns": [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])],
                    "text_columns": [col for col in df.columns if df[col].dtype == 'object'],
                    "date_columns": [col for col in df.columns if 'date' in col.lower()]
                }
            }
        except Exception as e:
            logger.error(f"Error in list_available_columns: {e}")
            return {"error": f"Failed to get column information: {str(e)}"}

    def get_data_sample(self, file_id: str, n: int = 10) -> Dict[str, Any]:
        """
        Get a sample of the data.
        
        Args:
            file_id: ID of the uploaded file
            n: Number of rows to sample
            
        Returns:
            Dict with data sample
        """
        try:
            df = self.file_parser.get_dataframe(file_id)
            sample_size = min(n, len(df))
            
            return {
                "data_sample": {
                    "sample_size": sample_size,
                    "total_rows": len(df),
                    "data": df.head(sample_size).fillna('').to_dict("records")
                }
            }
        except Exception as e:
            logger.error(f"Error in get_data_sample: {e}")
            return {"error": f"Failed to get data sample: {str(e)}"}