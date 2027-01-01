from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

from app.router.task_classifier import classify_task
from app.router.model_router import select_model
from app.router.executor import execute_query

from app.agents.coding_agent import coding_agent
from app.agents.research_agent import research_agent
from app.agents.document_agent import document_agent
from app.agents.tool_agent import tool_agent


class AgentState(TypedDict, total=False):

    query: str
    document_text: Optional[str]
    document_mode: bool
    document_id: Optional[str]

    task: str
    decision: dict
    result: dict
    error: str


# ---------------- ANALYZE REQUEST ----------------


def analyze_request(state):

    query = state["query"]

    if state.get("document_mode") or state.get("document_text"):

        task = "document"

        decision = {
            "task": task,
            "selected_model": "qwen",
            "reason": "Document analysis requested",
        }

    else:

        task = classify_task(query)

        if task == "tool":

            decision = {
                "task": task,
                "selected_model": "qwen",
                "reason": "MCP tool execution requested",
            }

        else:
            decision = select_model(query)

    return {
        "task": task,
        "decision": decision,
    }


# ---------------- AGENT NODES ----------------


def coding_node(state):

    result = coding_agent(state["query"])

    return {"result": result}


def research_node(state):

    # Pass the router's decision to the research agent.
    decision = state.get("decision", {})

    result = research_agent(
        query=state["query"],
        decision=decision,
    )

    return {"result": result}


def document_node(state):

    document_id = state.get("document_id")

    if not document_id:
        return {"error": "A document ID is required for document analysis."}

    result = document_agent(
        query=state["query"],
        document_id=document_id,
    )

    return {"result": result}


def tool_node(state):

    result = tool_agent(state["query"])

    return {"result": result}


def general_node(state):

    result = execute_query(
        query=state["query"],
        decision=state["decision"],
    )

    return {"result": result}


# ---------------- ROUTING ----------------


def route_request(state):

    task = state["task"]

    if task == "coding":
        return "coding"

    if task == "research":
        return "research"

    if task == "document":
        return "document"

    if task == "tool":
        return "tool"

    return "general"


# ---------------- GRAPH ----------------

workflow = StateGraph(AgentState)

workflow.add_node("analyze", analyze_request)
workflow.add_node("coding", coding_node)
workflow.add_node("research", research_node)
workflow.add_node("document", document_node)
workflow.add_node("tool", tool_node)
workflow.add_node("general", general_node)

workflow.set_entry_point("analyze")

workflow.add_conditional_edges(
    "analyze",
    route_request,
    {
        "coding": "coding",
        "research": "research",
        "document": "document",
        "tool": "tool",
        "general": "general",
    },
)

workflow.add_edge("coding", END)
workflow.add_edge("research", END)
workflow.add_edge("document", END)
workflow.add_edge("tool", END)
workflow.add_edge("general", END)

supervisor_graph = workflow.compile()


# ---------------- PUBLIC FUNCTION ----------------


def run_supervisor(
    query: str,
    document_text=None,
    document_mode=False,
    document_id=None,
):

    initial_state = {
        "query": query,
        "document_text": document_text,
        "document_mode": document_mode,
        "document_id": document_id,
    }

    final_state = supervisor_graph.invoke(initial_state)

    task = final_state.get("task")
    decision = final_state.get("decision", {})

    if final_state.get("error"):

        return {
            "agent": "supervisor",
            "task": task,
            "decision": decision,
            "result": {
                "response": final_state["error"],
            },
        }

    agent_result = final_state.get("result", {})

    if not isinstance(agent_result, dict):
        agent_result = {
            "response": str(agent_result),
        }

    return {
        "agent": agent_result.get("agent", "supervisor"),
        "task": task,
        "decision": decision,
        "result": agent_result,
    }
