# file_parser.py
import pandas as pd
import json
import io
import PyPDF2
import logging
from typing import Any, Dict, Union
from fastapi import UploadFile, HTTPException

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

class FileParser:
    """Handles parsing of uploaded files into structured data or text."""

    async def parse_file(self, file: UploadFile) -> Dict[str, Any]:
        """Detect file type and parse accordingly."""
        content = await file.read()
        filename = file.filename.lower()

        try:
            if filename.endswith(".csv") or file.content_type == "text/csv":
                logging.info(f"📄 Parsing CSV file: {file.filename}")
                return self._parse_csv(content)

            elif filename.endswith((".xls", ".xlsx")) or file.content_type in [
                "application/vnd.ms-excel",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ]:
                logging.info(f"📘 Parsing Excel file: {file.filename}")
                return self._parse_excel(content)

            elif filename.endswith(".json") or file.content_type == "application/json":
                logging.info(f"🧩 Parsing JSON file: {file.filename}")
                return self._parse_json(content)

            elif filename.endswith(".pdf") or file.content_type == "application/pdf":
                logging.info(f"📕 Parsing PDF file: {file.filename}")
                return self._parse_pdf(content)

            else:
                # Fallback: try plain text decoding
                logging.warning(f"⚠️ Unknown file type, attempting to read as text: {file.filename}")
                return {
                    "type": "text",
                    "text": content.decode("utf-8", errors="ignore")[:5000],
                }

        except Exception as e:
            logging.error(f"❌ Error parsing file {file.filename}: {e}")
            raise HTTPException(
                status_code=400,
                detail=f"Error parsing file '{file.filename}': {str(e)}",
            )

    def _parse_csv(self, content: bytes) -> Dict[str, Any]:
        """Parse CSV file into comprehensive structure."""
        df = pd.read_csv(io.BytesIO(content))
        return self._create_comprehensive_data(df, "csv")

    def _parse_excel(self, content: bytes) -> Dict[str, Any]:
        """Parse Excel file into comprehensive structure."""
        df = pd.read_excel(io.BytesIO(content))
        return self._create_comprehensive_data(df, "excel")

    def _create_comprehensive_data(self, df: pd.DataFrame, file_type: str) -> Dict[str, Any]:
        """Create comprehensive data structure for LLM analysis."""
        result = {
            "type": file_type,
            "columns": df.columns.tolist(),
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "shape": f"{len(df)} rows × {len(df.columns)} columns",
            "data_preview": df.head(20).fillna('').to_dict("records"),
        }
        
        # Add comprehensive analysis
        result.update(self._get_comprehensive_analysis(df))
        
        # Add column insights for better question understanding
        result["column_insights"] = self._get_column_insights(df)
        
        return result

    def _get_comprehensive_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive data analysis for LLM."""
        analysis = {}
        
        # Column analysis
        analysis["column_analysis"] = self._analyze_columns(df)
        
        # Key aggregations for common business questions
        analysis["key_aggregations"] = self._get_key_aggregations(df)
        
        # Top lists for common queries
        analysis["top_lists"] = self._get_top_lists(df)
        
        # Date analysis if date columns exist
        analysis["date_analysis"] = self._analyze_dates(df)
        
        return analysis

    def _analyze_columns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze each column in detail."""
        column_info = {}
        for col in df.columns:
            col_data = {
                "data_type": str(df[col].dtype),
                "non_null_count": int(df[col].count()),
                "null_count": int(df[col].isnull().sum()),
                "unique_count": int(df[col].nunique())
            }
            
            # Sample values for analysis
            if df[col].nunique() <= 20:
                col_data["unique_values"] = df[col].dropna().unique().tolist()
            elif df[col].dtype == 'object':
                col_data["sample_values"] = df[col].dropna().head(10).tolist()
            
            # Basic stats for numeric columns
            if pd.api.types.is_numeric_dtype(df[col]):
                col_data["numeric_stats"] = {
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "sum": float(df[col].sum()),
                    "median": float(df[col].median())
                }
            
            column_info[col] = col_data
        
        return column_info

    def _get_key_aggregations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get key aggregations for common business questions."""
        aggregations = {}
        
        # Sales-related aggregations
        sales_columns = [col for col in df.columns if any(word in col.lower() for word in ['sales', 'revenue', 'amount', 'price'])]
        for col in sales_columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                aggregations[f"total_{col}"] = float(df[col].sum())
                aggregations[f"average_{col}"] = float(df[col].mean())
        
        # Quantity-related aggregations
        quantity_columns = [col for col in df.columns if 'quantity' in col.lower() or 'qty' in col.lower()]
        for col in quantity_columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                aggregations[f"total_{col}"] = float(df[col].sum())
        
        # Profit-related aggregations
        profit_columns = [col for col in df.columns if 'profit' in col.lower()]
        for col in profit_columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                aggregations[f"total_{col}"] = float(df[col].sum())
                aggregations[f"average_{col}"] = float(df[col].mean())
        
        return aggregations
    def _get_column_insights(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get insights about available columns for better question answering."""
        insights = {
            "available_columns": df.columns.tolist(),
            "column_groups": {
                "customer_columns": [col for col in df.columns if any(word in col.lower() for word in ['customer', 'client'])],
                "sales_columns": [col for col in df.columns if any(word in col.lower() for word in ['sales', 'revenue', 'amount'])],
                "location_columns": [col for col in df.columns if any(word in col.lower() for word in ['county', 'region', 'city', 'town', 'location'])],
                "product_columns": [col for col in df.columns if any(word in col.lower() for word in ['product', 'category', 'item'])], 
                "date_columns": [col for col in df.columns if any(word in col.lower() for word in ['date', 'time'])]
            }
        }
        return insights

    def _get_top_lists(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate top lists for common queries with proper name handling."""
        top_lists = {}
        
        # Customer-related columns
        customer_id_columns = [col for col in df.columns if any(word in col.lower() for word in ['customer id', 'client id', 'cust_id'])]
        customer_name_columns = [col for col in df.columns if any(word in col.lower() for word in ['customer name', 'client name', 'customer', 'name'])]
        sales_columns = [col for col in df.columns if any(word in col.lower() for word in ['sales', 'revenue', 'amount'])]
        
        # Top customers by sales - with names if available
        if customer_id_columns and sales_columns:
            customer_id_col = customer_id_columns[0]
            sales_col = sales_columns[0]
            
            if pd.api.types.is_numeric_dtype(df[sales_col]):
                try:
                    # If we have customer names, include them
                    if customer_name_columns:
                        customer_name_col = customer_name_columns[0]
                        # Group by both ID and name to get proper names
                        customer_sales = df.groupby([customer_id_col, customer_name_col])[sales_col].sum().reset_index()
                        top_customers = customer_sales.nlargest(10, sales_col)
                        
                        # Create a clean dictionary with ID + Name
                        top_customers_dict = {}
                        for _, row in top_customers.iterrows():
                            key = f"{row[customer_id_col]} - {row[customer_name_col]}"
                            top_customers_dict[key] = float(row[sales_col])
                        
                        top_lists["top_customers_by_sales"] = top_customers_dict
                    else:
                        # Only IDs available
                        top_customers = df.groupby(customer_id_col)[sales_col].sum().nlargest(10)
                        top_lists["top_customers_by_sales"] = top_customers.to_dict()
                        
                except Exception as e:
                    logging.warning(f"⚠️ Error calculating top customers: {e}")
                    # Fallback: simple grouping by ID
                    try:
                        top_customers = df.groupby(customer_id_col)[sales_col].sum().nlargest(10)
                        top_lists["top_customers_by_sales"] = top_customers.to_dict()
                    except:
                        pass
        
        # Top products/categories
        category_columns = [col for col in df.columns if any(word in col.lower() for word in ['category', 'product', 'item'])]
        if category_columns and sales_columns:
            category_col = category_columns[0]
            sales_col = sales_columns[0]
            if pd.api.types.is_numeric_dtype(df[sales_col]):
                try:
                    top_categories = df.groupby(category_col)[sales_col].sum().nlargest(10)
                    top_lists["top_categories_by_sales"] = top_categories.to_dict()
                except:
                    pass
        
        # Top regions/counties
        location_columns = [col for col in df.columns if any(word in col.lower() for word in ['county', 'region', 'city', 'town'])]
        if location_columns and sales_columns:
            location_col = location_columns[0]
            sales_col = sales_columns[0]
            if pd.api.types.is_numeric_dtype(df[sales_col]):
                try:
                    top_locations = df.groupby(location_col)[sales_col].sum().nlargest(10)
                    top_lists["top_locations_by_sales"] = top_locations.to_dict()
                except:
                    pass
        
        return top_lists

    def _analyze_dates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze date columns for time-based queries."""
        date_analysis = {}
        date_columns = [col for col in df.columns if any(word in col.lower() for word in ['date', 'time'])]
        
        for date_col in date_columns:
            try:
                # Try to convert to datetime
                df_temp = df.copy()
                df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors='coerce')
                valid_dates = df_temp[date_col].dropna()
                
                if not valid_dates.empty:
                    date_analysis[date_col] = {
                        "date_range": {
                            "start": valid_dates.min().strftime('%Y-%m-%d'),
                            "end": valid_dates.max().strftime('%Y-%m-%d')
                        },
                        "total_days": (valid_dates.max() - valid_dates.min()).days,
                        "unique_dates_count": valid_dates.nunique()
                    }
            except:
                date_analysis[date_col] = "Could not parse as dates"
        
        return date_analysis
    

    def _parse_json(self, content: bytes) -> Dict[str, Any]:
        """Parse JSON file."""
        try:
            data = json.loads(content.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON format: {str(e)}")

        return {
            "type": "json",
            "keys": list(data.keys()) if isinstance(data, dict) else None,
            "data": data,
        }

    def _parse_pdf(self, content: bytes) -> Dict[str, Any]:
        """Extract text content from PDF."""
        pdf_file = io.BytesIO(content)
        reader = PyPDF2.PdfReader(pdf_file)

        text = ""
        for i, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
                text += f"\n--- Page {i + 1} ---\n{page_text}"
            except Exception as e:
                logging.warning(f"⚠️ Failed to read page {i + 1}: {e}")

        return {
            "type": "pdf",
            "page_count": len(reader.pages),
            "text": text[:8000] if text else "No extractable text found.",
        }