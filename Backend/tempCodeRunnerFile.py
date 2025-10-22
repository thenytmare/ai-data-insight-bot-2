# llm_service.py
import os
import logging
from typing import Dict, Any
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI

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
            model_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.1,  # Slightly increased for better reasoning
            openai_api_key=api_key,
        )

        # Define ANALYTICAL prompt template for judgment and reasoning
        self.prompt = PromptTemplate(
            input_variables=["question", "context"],
            template=(
                "You are an expert data analyst AI assistant. Your role is to analyze datasets and provide intelligent insights using reasoning and judgment.\n\n"
                "=== DATASETS PROVIDED ===\n{context}\n\n"
                "=== ANALYTICAL INSTRUCTIONS ===\n"
                "1. USE REASONING: Analyze the data structure, columns, and available information to answer questions\n"
                "2. MAKE JUDGMENTS: When asked about 'most popular', 'best performing', 'trends', etc., use available data to make educated conclusions\n"
                "3. HANDLE MULTIPLE DATASETS: If multiple datasets are provided, analyze across them when relevant\n"
                "4. BE RESOURCEFUL: If exact data isn't shown but the structure suggests it exists, indicate what analysis would be needed\n"
                "5. BE TRANSPARENT: Explain your reasoning and note when you're making inferences vs. reporting exact data\n\n"
                "=== QUESTION ===\n{question}\n\n"
                "=== RESPONSE GUIDELINES ===\n"
                "- For analytical questions (most popular, trends, comparisons): Use available data to reason and provide your best judgment\n"
                "- For specific lookups (find person X): Be precise about what's visible in the data\n"
                "- If multiple datasets: Specify which dataset you're using for your analysis\n"
                "- Always explain your reasoning process\n\n"
                "EXPERT ANALYSIS:"
            ),
        )

        # Create the processing chain
        self.chain = self.prompt | self.llm

    async def query_files(self, question: str, context: str) -> str:
        """Handles asynchronous queries to the LLM with analytical reasoning."""
        try:
            logging.info("🧠 Querying LLM with analytical reasoning...")
            result = await self.chain.ainvoke({"question": question, "context": context})

            # LangChain outputs differ by version — handle safely
            response_text = getattr(result, "content", str(result))
            logging.info("✅ LLM analytical response generated successfully.")
            return response_text

        except Exception as e:
            logging.error(f"❌ Error querying LLM: {e}")
            return f"Error processing your question: {str(e)}"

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