# orchestrator.py
import logging
from typing import Dict, Any, List
from file_parser import FileParser
from data_tools import DataProcessingTools
from llm_service import LLMService

logger = logging.getLogger(__name__)

class MzimaOrchestrator:
    """
    Pure orchestrator - no computations, only coordination and decision making.
    Responsibilities:
    - Coordinates between file parser, data tools, and LLM service
    - Formats information for LLM
    - Decides when computations are needed
    - Packages final responses
    """

    def __init__(self):
        self.file_parser = FileParser()
        self.data_tools = DataProcessingTools(self.file_parser)
        self.llm_service = LLMService()
        
        # Tool descriptions for LLM context (just metadata, no computation logic)
        self.tool_descriptions = """
AVAILABLE DATA TOOLS:

1. get_data_stats(file_id, column_name=None)
   - Get statistics for a column or entire dataset

2. filter_data(file_id, conditions)
   - Filter data based on conditions

3. aggregate_data(file_id, group_by, metrics, operations=None)
   - Aggregate data by specified columns

4. get_top_values(file_id, value_column, n=10, order="desc")
   - Get top N values by specified column

5. search_data(file_id, search_term, columns=None)
   - Search for text in specified columns

6. calculate_metrics(file_id, metrics_config)
   - Calculate custom metrics

USAGE: All tools require file_id to reference the dataset.
"""

    async def handle_user_question(self, question: str, file_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main entry point - coordinates the entire flow without computations.
        
        Args:
            question: User's question about the data
            file_context: File context from file_parser.parse_file()
            
        Returns:
            Dict with LLM analysis and computation results
        """
        try:
            logger.info(f"🎯 Handling user question: {question}")
            
            # Step 1: Format context for LLM
            context_str = self._format_file_context(file_context)
            logger.info("📋 Formatted context for LLM")
            
            # Step 2: Get LLM analysis and tool suggestions
            llm_analysis = await self.llm_service.analyze_data_question(
                question=question,
                context=context_str,
                available_tools=self.tool_descriptions
            )
            logger.info("🧠 Received LLM analysis")
            
            # Step 3: Decide if computations are needed (just decision, no computation)
            should_compute = self._should_compute_data(question, file_context, llm_analysis)
            
            # Step 4: Package final response
            response = {
                "llm_analysis": llm_analysis,
                "computation_recommendation": should_compute,
                "file_context": file_context,
                "success": True
            }
            
            logger.info("✅ Successfully coordinated user question")
            return response
            
        except Exception as e:
            logger.error(f"❌ Error orchestrating user question: {e}")
            return {
                "error": f"Failed to process question: {str(e)}",
                "llm_analysis": None,
                "computation_recommendation": None,
                "success": False
            }

    def _should_compute_data(self, question: str, file_context: Dict[str, Any], llm_analysis: str) -> Dict[str, Any]:
        """
        Pure decision maker - determines if computations are needed without executing them.
        
        Returns:
            Dict with computation recommendations and parameters
        """
        if not file_context:
            return {"should_compute": False, "reason": "No file context available"}
            
        file_id = next(iter(file_context.keys()))
        question_lower = question.lower()
        
        recommendation = {
            "should_compute": False,
            "recommended_tools": [],
            "suggested_parameters": {},
            "reason": ""
        }
        
        # Decision logic - only determines WHAT should be computed, doesn't compute
        if any(word in question_lower for word in ['total', 'sum', 'aggregate', 'by region', 'by category']):
            recommendation.update({
                "should_compute": True,
                "recommended_tools": ["aggregate_data"],
                "reason": "Question requires aggregation computation"
            })
            
        elif any(word in question_lower for word in ['top', 'highest', 'lowest', 'best', 'worst']):
            recommendation.update({
                "should_compute": True,
                "recommended_tools": ["get_top_values"],
                "reason": "Question requires top values computation"
            })
            
        elif any(word in question_lower for word in ['average', 'mean', 'statistic', 'distribution']):
            recommendation.update({
                "should_compute": True,
                "recommended_tools": ["get_data_stats"],
                "reason": "Question requires statistical computation"
            })
            
        elif any(word in question_lower for word in ['how many', 'count of', 'number of']):
            recommendation.update({
                "should_compute": True,
                "recommended_tools": ["get_data_stats"],
                "reason": "Question requires count computation"
            })
        
        else:
            recommendation["reason"] = "Question is analytical only, no computations needed"
        
        # Add file context to recommendation
        recommendation["file_id"] = file_id
        
        logger.info(f"🤔 Computation recommendation: {recommendation}")
        return recommendation

    def _format_file_context(self, file_context: Dict[str, Any]) -> str:
        """
        Formats file context into LLM-readable string.
        Pure formatting - no computations.
        """
        context_parts = ["📊 AVAILABLE DATASETS:"]
        
        for file_id, file_info in file_context.items():
            context_parts.append(f"\n--- {file_info['filename']} (ID: {file_id}) ---")
            context_parts.append(f"📁 Type: {file_info['file_type']}")
            
            data_context = file_info['data_context']
            structure = data_context['structure']
            
            context_parts.append(f"📐 Structure: {structure['total_rows']} rows × {structure['total_columns']} columns")
            context_parts.append(f"🏷️ Columns: {', '.join(structure['columns'])}")
            
            if 'data_sample' in data_context and data_context['data_sample']:
                context_parts.append("🔍 Sample Data:")
                for i, record in enumerate(data_context['data_sample'][:3], 1):
                    context_parts.append(f"  {i}. {record}")
            
            if 'column_characteristics' in data_context:
                chars = data_context['column_characteristics']
                if chars.get('numeric_columns'):
                    context_parts.append(f"🔢 Numeric columns: {', '.join(chars['numeric_columns'])}")
                if chars.get('text_columns'):
                    context_parts.append(f"📝 Text columns: {', '.join(chars['text_columns'])}")
        
        return "\n".join(context_parts)

    # Pure coordination methods - no computations
    def get_available_files(self) -> List[str]:
        """Get list of all loaded file IDs - pure metadata."""
        return list(self.file_parser.data_registry.keys())
    
    def get_file_metadata(self, file_id: str) -> Dict[str, Any]:
        """Get file metadata - pure information, no computations."""
        return self.file_parser.get_file_metadata(file_id)
    
    def clear_files(self) -> None:
        """Clear all loaded files - pure management."""
        self.file_parser.data_registry.clear()
        logger.info("🧹 Cleared all loaded files")