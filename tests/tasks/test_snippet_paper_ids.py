# pylint: disable=missing-module-docstring,missing-function-docstring
"""The ArxivDIGESTables snippet tool sends paper_ids as one comma-separated
string, which is what the Asta snippet service accepts (a Python list is
refused). No network: the Asta MCP snippet tool is replaced by a fake."""

from unittest.mock import patch

import pytest
from inspect_ai.model import ModelName
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolDef

from astabench.evals.arxivdigestables.task import setup_snippet_tool

ALLOWED_CORPUS_IDS = ["111", "222", "333"]


def make_fake_snippet_tool(calls: list[dict]):
    async def snippet_search(
        query: str, limit: int = 10, paper_ids: str | None = None
    ) -> str:
        """Search for text snippets.

        Args:
            query: Plain-text search query.
            limit: Maximum number of results.
            paper_ids: Comma-separated list of paper ids.
        """
        calls.append({"query": query, "limit": limit, "paper_ids": paper_ids})
        return '{"data": []}'

    return ToolDef(snippet_search, name="snippet_search").as_tool()


async def run_restricted_snippet_tool(**tool_kwargs) -> list[dict]:
    calls: list[dict] = []
    with patch(
        "astabench.evals.arxivdigestables.task.make_asta_mcp_tools",
        return_value=[make_fake_snippet_tool(calls)],
    ):
        solver = setup_snippet_tool()

    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="",
        messages=[],
        metadata={"corpus_ids": ALLOWED_CORPUS_IDS},
    )

    async def generate(state, *args, **kwargs):
        return state

    state = await solver(state, generate)
    (restricted_tool,) = state.tools
    await restricted_tool(query="energy harvesting", limit=5, **tool_kwargs)
    return calls


@pytest.mark.asyncio
async def test_snippet_tool_sends_requested_paper_ids_as_one_string():
    calls = await run_restricted_snippet_tool(
        paper_ids="CorpusId:111,CorpusId:333,CorpusId:999"
    )

    assert len(calls) == 1
    sent = calls[0]["paper_ids"]
    assert isinstance(sent, str)
    # Ids outside the sample's papers are still dropped.
    assert set(sent.split(",")) == {"CorpusId:111", "CorpusId:333"}


@pytest.mark.asyncio
async def test_snippet_tool_sends_all_allowed_paper_ids_as_one_string():
    calls = await run_restricted_snippet_tool()

    assert len(calls) == 1
    sent = calls[0]["paper_ids"]
    assert isinstance(sent, str)
    assert set(sent.split(",")) == {f"CorpusId:{x}" for x in ALLOWED_CORPUS_IDS}
