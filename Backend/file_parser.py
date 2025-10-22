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
        """Create basic data structure for LLM analysis - no computations."""
        result = {
            "type": file_type,
            "columns": df.columns.tolist(),
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "shape": f"{len(df)} rows × {len(df.columns)} columns",
            "sample_data": df.head(5).fillna('').to_dict("records"),  # Only first 5 rows
            "column_types": {col: str(df[col].dtype) for col in df.columns},
            "has_nulls": {col: int(df[col].isnull().sum()) for col in df.columns},
            "raw_data": df  # Store the actual DataFrame for tools
        }
        
        return result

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