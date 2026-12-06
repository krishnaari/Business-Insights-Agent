"""Shared LLM plumbing: every sub-agent is a LangChain `create_agent` on an AWS Bedrock model.

In offline mode (the default, used by CI) each agent runs a deterministic plan
over the same tools, so the project is testable with no AWS account.
"""
from __future__ import annotations

from .config import AWS_REGION, BEDROCK_MODEL_ID


def bedrock_model(temperature: float = 0.0):
    from langchain_aws import ChatBedrockConverse

    if not BEDROCK_MODEL_ID:
        raise RuntimeError("Set BEDROCK_MODEL_ID to a Bedrock model or inference profile id")
    return ChatBedrockConverse(model=BEDROCK_MODEL_ID, region_name=AWS_REGION, temperature=temperature)


def run_bedrock_agent(system_prompt: str, tools: list, request: str) -> tuple[str, list[str]]:
    """Run one tool-calling agent on Bedrock and return (final answer, tools called)."""
    from langchain.agents import create_agent

    agent = create_agent(bedrock_model(), tools=tools, system_prompt=system_prompt)
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    called = [tc["name"] for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []]
    return result["messages"][-1].content, called
