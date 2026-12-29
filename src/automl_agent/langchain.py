"""The agent's tools as LangChain tools, for use inside your own LangChain or LangGraph agent.

from langchain.agents import create_agent
agent = create_agent("groq:openai/gpt-oss-120b", tools=langchain_tools(session))
"""

from __future__ import annotations

import json


def langchain_tools(session) -> list:
    from langchain_core.tools import StructuredTool

    from .agent import TOOLS, run_tool
    from .util import AgentError

    def wrap(name: str):
        def call(**arguments) -> str:
            try:
                result = run_tool(session, name, arguments)
            except AgentError as error:
                return f"Error: {error}"
            return json.dumps({"text": result["text"], "data": result["blocks"]})[:6000]

        return call

    return [
        StructuredTool(name=name, description=tool["description"], args_schema=tool["schema"], func=wrap(name))
        for name, tool in TOOLS.items()
    ]
