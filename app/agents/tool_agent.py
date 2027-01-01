import json

from app.mcp.client import get_tools, execute_mcp_tool
from app.models.provider_factory import get_ollama_model


def tool_agent(query: str):

    # Discover available MCP tools
    available_tools = get_tools()

    tool_descriptions = [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.inputSchema,
        }
        for tool in available_tools
    ]

    prompt = f"""
You are an AI assistant with access to external MCP tools.

Available tools:
{json.dumps(tool_descriptions, indent=2)}

User query:
{query}

Decide whether a tool is required.

If a tool is required, return ONLY valid JSON:
{{
    "tool": "calculator",
    "arguments": {{
        "expression": "25 * 10"
    }}
}}

For current time queries, use get_current_time.

If no tool is required, return:
{{
    "tool": "none",
    "arguments": {{}}
}}

Never invent tool names or arguments.
"""

    model = get_ollama_model()
    response = model.invoke(prompt)

    try:
        decision = json.loads(response.content)

    except (json.JSONDecodeError, TypeError):
        return {
            "agent": "tool_agent",
            "tool": None,
            "response": response.content,
            "tool_result": None,
        }

    tool_name = decision.get("tool")
    arguments = decision.get("arguments", {})

    if tool_name == "none":
        return {
            "agent": "tool_agent",
            "tool": None,
            "response": "No external tool was required.",
            "tool_result": None,
        }

    allowed_tools = {tool.name: tool for tool in available_tools}

    if tool_name not in allowed_tools:
        raise ValueError("The model selected an unavailable tool.")

    # Validate tool arguments against the discovered schema.
    schema = allowed_tools[tool_name].inputSchema
    required = schema.get("required", [])
    properties = schema.get("properties", {})

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")

    if set(arguments) - set(properties):
        raise ValueError("Unexpected tool arguments.")

    if any(key not in arguments for key in required):
        raise ValueError("Required tool arguments are missing.")

    tool_result = execute_mcp_tool(
        tool_name,
        arguments,
    )

    # Ask the model to explain the tool result.
    final_prompt = f"""
User question:
{query}

Tool used:
{tool_name}

Tool result:
{tool_result}

Explain the result clearly and directly.
Do not invent additional tool results.
"""

    final_response = model.invoke(final_prompt)

    return {
        "agent": "tool_agent",
        "tool": tool_name,
        "tool_result": tool_result,
        "response": final_response.content,
    }
