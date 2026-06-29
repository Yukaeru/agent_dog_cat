from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from agent.nodes import (
    AgentState,
    data_extractor_node,
    anomaly_screener_node,
    primary_predictor_node,
    guideline_validator_node,
    cross_checker_node,
    report_generator_node,
    translator_node
)

def route_after_screening(state: AgentState) -> str:
    if state.get("is_anomalous", False):
        return "predict"
    return "report"

def create_workflow():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("extract_data", data_extractor_node)
    workflow.add_node("screen_anomaly", anomaly_screener_node)
    workflow.add_node("predict_disease", primary_predictor_node)
    workflow.add_node("translate_insights", translator_node)
    workflow.add_node("validate_guidelines", guideline_validator_node)
    workflow.add_node("cross_check", cross_checker_node)
    workflow.add_node("generate_report", report_generator_node)

    # Set Entry Point
    workflow.set_entry_point("extract_data")
    workflow.add_edge("extract_data", "screen_anomaly")

    # Conditional Branching
    workflow.add_conditional_edges(
        "screen_anomaly",
        route_after_screening,
        {
            "predict": "predict_disease",
            "report": "generate_report"
        }
    )

    # Connect rest of graph
    workflow.add_edge("predict_disease", "translate_insights")
    workflow.add_edge("translate_insights", "validate_guidelines")
    workflow.add_edge("validate_guidelines", "cross_check")
    workflow.add_edge("cross_check", "generate_report")
    workflow.add_edge("generate_report", END)

    # Compile with memory to allow human-in-the-loop (interrupt)
    memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["generate_report"]
    )
    
    return app
