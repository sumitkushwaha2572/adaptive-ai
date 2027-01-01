import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]


server_parameters = StdioServerParameters(
    command=sys.executable,
    args=[
        "-m",
        "app.mcp.server",
    ],
    cwd=str(PROJECT_ROOT),
)


async def discover_tools():

    async with stdio_client(server_parameters) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print("\nDiscovered MCP tools:")

            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description}")

            return tools.tools


async def call_mcp_tool(tool_name: str, arguments: dict):

    async with stdio_client(server_parameters) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            result = await session.call_tool(
                tool_name,
                arguments=arguments,
            )

            return [item.text for item in result.content if hasattr(item, "text")]


def get_tools():
    return asyncio.run(discover_tools())


def execute_mcp_tool(tool_name: str, arguments: dict):
    return asyncio.run(call_mcp_tool(tool_name, arguments))


if __name__ == "__main__":

    get_tools()

    print("\nCalculator test:")
    print(
        execute_mcp_tool(
            "calculator",
            {"expression": "25 * (10 + 5)"},
        )
    )

    print("\nTime test:")
    print(
        execute_mcp_tool(
            "get_current_time",
            {"timezone_name": "Asia/Kolkata"},
        )
    )
