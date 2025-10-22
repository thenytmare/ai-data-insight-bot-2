# llm_service.py
import os
import logging
import numpy as np
from typing import Dict, Any
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from tools import data_tools

# Load environment variables from .env file
load_dotenv()

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

class LLMService:
    """Service for handling interactions with OpenAI models using LangChain."""

    def __init__(self):
        # Load API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("❌ OPENAI_API_KEY not found in environment variables. Please check your .env file.")

        # Log partial key for debugging
        logging.info(f"🔑 OpenAI API Key loaded (first 10 chars): {api_key[:10]}...")

        # Initialize OpenAI Chat model
        self.llm = ChatOpenAI(
            model_name=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
            temperature=0.1,  # Slightly increased for better reasoning
            openai_api_key=api_key,
        )

        # Define ANALYTICAL prompt template with tool usage
        self.prompt = PromptTemplate(
            input_variables=["question", "context"],
            template=(
                "You are an expert data analyst AI assistant. You have access to computation tools to analyze data.\n\n"
                "=== DATASETS PROVIDED ===\n{context}\n\n"
                "=== AVAILABLE TOOLS ===\n"
                "You have access to these computation tools:\n"
                "- get_all_columns(df): Get all column names and basic info\n"
                "- calculate_summary_stats(df, column): Get mean, median, min, max, sum, etc.\n"
                "- calculate_total(df, column): Calculate sum of numeric column\n"
                "- calculate_average(df, column): Calculate average of numeric column\n"
                "- get_top_values(df, column, count): Get most frequent values\n"
                "- get_top_by_numeric(df, group_col, value_col, count): Get top groups by sum\n"
                "- filter_data(df, column, value): Filter rows by value\n"
                "- get_column_info(df, column): Get detailed column information\n"
                "- find_rows_by_value(df, column, value): Find specific rows\n"
                "- calculate_percentage(df, column, value): Calculate percentage\n"
                "- get_date_range(df, column): Get date range for date columns\n"
                "- group_by_and_aggregate(df, group_col, agg_col, operation): Group and aggregate\n\n"
                "=== INSTRUCTIONS ===\n"
                "1. ANALYZE the question to determine what computation is needed\n"
                "2. USE TOOLS to perform calculations instead of making assumptions\n"
                "3. CALL TOOLS with appropriate parameters based on the data structure\n"
                "4. INTERPRET results and provide clear explanations\n"
                "5. BE TRANSPARENT about what tools you used and why\n\n"
                "=== QUESTION ===\n{question}\n\n"
                "=== RESPONSE FORMAT ===\n"
                "1. Identify what computation is needed\n"
                "2. Use appropriate tools to get the data\n"
                "3. Present results clearly\n"
                "4. Explain your analysis\n\n"
                "ANALYSIS:"
            ),
        )

        # Create the processing chain
        self.chain = self.prompt | self.llm

    async def query_files(self, question: str, context: str, session_data: Dict[str, Any] = None) -> str:
        """Handles asynchronous queries to the LLM with tool access."""
        try:
            logging.info("🧠 Querying LLM with tool access...")
            
            # For now, we'll use a simple approach where the LLM suggests tools
            # In a more advanced implementation, you'd use function calling
            result = await self.chain.ainvoke({"question": question, "context": context})

            # LangChain outputs differ by version — handle safely
            response_text = getattr(result, "content", str(result))
            
            # Check if the response suggests using tools
            if "calculate_" in response_text.lower() or "get_" in response_text.lower():
                # Extract tool suggestions and execute them
                tool_results = await self._execute_suggested_tools(response_text, session_data)
                if tool_results:
                    response_text += f"\n\n=== COMPUTATION RESULTS ===\n{tool_results}"
            
            logging.info("✅ LLM response with tools generated successfully.")
            return response_text

        except Exception as e:
            logging.error(f"❌ Error querying LLM: {e}")
            return f"Error processing your question: {str(e)}"
    
    async def _execute_suggested_tools(self, response_text: str, session_data: Dict[str, Any]) -> str:
        """Execute tools suggested by the LLM response."""
        try:
            # Get DataFrame from session
            df = data_tools.get_dataframe_from_session(session_data)
            if df is None:
                return "No raw data available for computations."
            
            # Simple tool execution based on common patterns
            results = []
            
            # Check for top values requests (most popular, frequent, etc.) - PRIORITY
            if any(word in response_text.lower() for word in ["popular", "frequent", "top", "most"]):
                # Check for specific column mentions
                if "product name" in response_text.lower():
                    result = data_tools.get_top_values(df, "Product Name", 10)
                    results.append(result)
                elif "category" in response_text.lower():
                    result = data_tools.get_top_values(df, "Category", 10)
                    results.append(result)
                elif "customer" in response_text.lower():
                    result = data_tools.get_top_values(df, "Customer Name", 10)
                    results.append(result)
                elif "county" in response_text.lower():
                    result = data_tools.get_top_values(df, "County", 10)
                    results.append(result)
                else:
                    # Default to Product Name if no specific column mentioned
                    result = data_tools.get_top_values(df, "Product Name", 10)
                    results.append(result)
            
            # Check for column name requests (only if no other tool was triggered)
            elif "column" in response_text.lower() and ("name" in response_text.lower() or "list" in response_text.lower()):
                result = data_tools.get_all_columns(df)
                results.append(result)
            
            # Check for summary stats requests
            elif "summary" in response_text.lower() or "statistics" in response_text.lower():
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                for col in numeric_cols[:3]:  # Limit to first 3 numeric columns
                    result = data_tools.calculate_summary_stats(df, col)
                    results.append(result)
            
            # Check for total requests
            elif "total" in response_text.lower():
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                for col in numeric_cols[:2]:  # Limit to first 2 numeric columns
                    result = data_tools.calculate_total(df, col)
                    results.append(result)
            
            if results:
                return "\n".join(results)
            else:
                return "Tools are available for computation. The LLM can suggest specific calculations based on your question."
            
        except Exception as e:
            logging.error(f"❌ Error executing tools: {e}")
            return f"Error executing tools: {str(e)}"

    def query_files_sync(self, question: str, context: str) -> str:
        """Synchronous fallback in case async execution fails."""
        try:
            logging.info("🧠 Querying LLM synchronously with analytical reasoning...")
            result = self.chain.invoke({"question": question, "context": context})
            response_text = getattr(result, "content", str(result))
            logging.info("✅ LLM analytical response generated successfully (sync).")
            return response_text
        except Exception as e:
            logging.error(f"❌ Error querying LLM synchronously: {e}")
            return f"Error: {str(e)}"