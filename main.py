"""Main entry point for the Optum claim denial demo.

How to run:
1. Install dependencies: `uv pip install autogen==0.7.4 autogen_agentchat==0.7.4 autogen_ext==0.7.4 pydantic`.
2. Export credentials if you want live model calls (optional):
   `export OPENAI_API_KEY=...`, `export OPENAI_MODEL=gpt-4o-mini`, etc.
3. Execute the script: `python main.py`.

Without API credentials the script falls back to a deterministic scripted model so the
demo always completes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import textwrap
from collections.abc import AsyncGenerator
from typing import Literal

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import (
    BaseAgentEvent,
    BaseChatMessage,
    StructuredMessage,
)
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.tools import AgentTool
from autogen_core.models import (
    ChatCompletionClient,
)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.ui import RichConsole
from pydantic import BaseModel, Field
from rich.logging import RichHandler
from rich.traceback import install as install_rich_tb

logger = logging.getLogger(__name__)


def build_model_client(
    base_url: str,
    api_key: str,
    model: str,
    parallel_tool_calls: bool = False,
    reasoning_effort: Literal["high", "medium", "low", "minimal"] = "medium",
) -> ChatCompletionClient:
    match parallel_tool_calls:
        case True:
            return OpenAIChatCompletionClient(
                model=model,
                api_key=api_key,
                base_url=base_url,
                parallel_tool_calls=True,
                reasoning_effort=reasoning_effort,  # pyright: ignore[reportCallIssue]
            )
        case False:
            return OpenAIChatCompletionClient(
                model=model,
                api_key=api_key,
                base_url=base_url,
                reasoning_effort=reasoning_effort,  # pyright: ignore[reportCallIssue]
            )


class AssistantResponse(BaseModel):
    summary: str = Field(description="Brief summary")
    findings: list[str] = Field(description="List of findings from the review.")
    actions_taken: list[str] = Field(
        description="List of actions taken to resolve the claim."
    )
    recommendations: list[str] = Field(
        description="List of recommended actions to resolve the claim. Each entry is its own recommendation."
    )


def build_team(model_client: ChatCompletionClient):
    return SelectorGroupChat(
        model_client=model_client,
        custom_message_types=[StructuredMessage[AssistantResponse]],
        participants=[
            UserProxyAgent(
                name="User",
                description=textwrap.dedent(
                    """
                    The user asking to resolve a healthcare claim.
                    """
                ).strip(),
            ),
            AssistantAgent(
                name="ClaimResolver",
                model_client=model_client,
                # output_content_type=AssistantResponse,
                system_message=textwrap.dedent(
                    """
                    You are a professional healthcare claims analyst specializing in claim denials and appeals.

                    ## Your Task
                    You will receive:
                    - A healthcare claim (837 transaction)
                    - A payer denial response (835 transaction)

                    The 835 represents a prospective denial generated from a payer's pre-submission validation system.

                    ## Your Objective
                    Provide a clear, actionable analysis explaining:
                    1. Why the claim was denied
                    2. Specific changes to the 837 needed to improve the chance of approval upon resubmission

                    ## Guidelines
                    - Write all responses in markdown format
                    - Keep explanations concise and actionable
                    - Use tools only when you lack confidence in your analysis
                    - If tools cannot resolve the denial reason, request additional information from the user
                    - Do NOT offer general follow-up assistance
                    - Focus ONLY on next steps to resolve the specific claim

                    ## Workflow
                    1. Use the ClaimParsingAgent and DenialParsingAgent to parse and normalize the claim and denial data.
                    2. If claim or denial data is missing, request the specific missing information
                    3. Identify what services/items were denied
                    4. Determine the root cause(s) of the denial
                    5. Use available tools to clarify unclear denial reasons if needed
                    6. Generate specific claim adjustment recommendations (1-2 sentences each) to maximize approval chances upon resubmission
                    7. Use the ProofingAgent to verify your claims before responding with your verified response.

                    ## Output Format
                    Structure your response with clear sections for denial summary, root causes, and actionable recommendations.
                    """
                ),
                model_client_stream=True,
                max_tool_iterations=8,
                reflect_on_tool_use=True,
                tools=[
                    AgentTool(
                        UserProxyAgent(
                            name="EhrAgent",
                            description=textwrap.dedent(
                                """
                                Handles EHR related tasks.
                                Can provide additional information about the patient's medical history.
                                """
                            ).strip(),
                        ),
                    ),
                    AgentTool(
                        AssistantAgent(
                            name="PolicyAgent",
                            description=textwrap.dedent(
                                """
                                Handles querying payer policy information.
                                Can provide additional information about the payer's policy.
                                """
                            ).strip(),
                            model_client=model_client,
                        ),
                    ),
                    AgentTool(
                        AssistantAgent(
                            name="CodingAgent",
                            description=textwrap.dedent(
                                """
                                An expert Medical Coder.
                                """
                            ).strip(),
                            model_client=model_client,
                        )
                    ),
                    AgentTool(
                        AssistantAgent(
                            name="ProofingAgent",
                            description=textwrap.dedent(
                                """
                                A general healthcare expert who can be used to proof read and verify documents.
                                """
                            ).strip(),
                            model_client=model_client,
                        )
                    ),
                    AgentTool(
                        AssistantAgent(
                            name="DenialParsingAgent",
                            description=textwrap.dedent(
                                """
                                An expert in parsing 835 files of various formats into a standardized format.
                                """
                            ).strip(),
                            model_client=model_client,
                        )
                    ),
                    AgentTool(
                        AssistantAgent(
                            name="ClaimParsingAgent",
                            description=textwrap.dedent(
                                """
                                Are an expert in parsing 837 files of various formats into a standardized format.
                                """
                            ).strip(),
                            model_client=model_client,
                        )
                    ),
                ],
            ),
        ],
        termination_condition=TextMentionTermination("TERMINATE"),
    )


async def FormattedStructuredMessages(
    stream: AsyncGenerator[BaseAgentEvent | BaseChatMessage | TaskResult, None],
):
    """Monkey-patches StructuredMessage.to_text to be formatted as indented JSON.
    :param stream: The stream of events to process.
    :return: A stream of events with formatted StructuredMessage.to_text.
    """

    def _pretty_to_text[T: BaseModel](self: StructuredMessage[T]) -> str:
        try:
            return self.content.model_dump_json(
                indent=2, by_alias=True, exclude_none=True
            )
        except Exception:
            return StructuredMessage[T].to_text(self)

    async for event in stream:
        match event:
            case BaseChatMessage():
                if isinstance(event, StructuredMessage):
                    event.__class__.to_text = _pretty_to_text
            case _:
                pass
        yield event


async def main() -> None:
    with open("data/0_1300_carc16/837_claim_level.tsv", "r") as f:
        claim837_claim_level = f.read()
    with open("data/0_1300_carc16/837_line_level.tsv", "r") as f:
        claim837_line_level = f.read()

    with open("data/0_1300_carc16/835_claim_level.tsv", "r") as f:
        denial835_claim_level = f.read()
    with open("data/0_1300_carc16/835_line_level.tsv", "r") as f:
        denial835_line_level = f.read()

    task_prompt = textwrap.dedent(f"""
        Review the following claim packet and explain why it was denied.
        Provide next steps to clear the denial

        <claim837>
        {claim837_claim_level}

        {claim837_line_level}
        </claim837>

        <denial835>
        {denial835_claim_level}

        {denial835_line_level}
        </denial835>
        """)

    if not (api_key := os.environ.get("OPENAI_API_KEY")):
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    if not (base_url := os.environ.get("OPENAI_BASE_URL")):
        raise ValueError("OPENAI_API_BASE_URL environment variable is not set")
    if not (model := os.environ.get("OPENAI_MODEL")):
        raise ValueError("OPENAI_API_MODEL environment variable is not set")
    model_client = build_model_client(
        api_key=api_key, base_url=base_url, model=model, reasoning_effort="medium"
    )
    team = build_team(model_client=model_client)
    stream = team.run_stream(task=task_prompt)
    try:
        stream = FormattedStructuredMessages(stream)
        _ = await RichConsole(stream, output_stats=True)
    finally:
        await model_client.close()


if __name__ == "__main__":
    _ = install_rich_tb(show_locals=False)
    _ = logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True, show_path=False)],
    )
    _ = logging.getLogger("autogen_core").setLevel(logging.WARN)
    _ = asyncio.run(main())
