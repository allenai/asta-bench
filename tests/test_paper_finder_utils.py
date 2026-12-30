import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest


@pytest.mark.asyncio
async def test_only_invalid_json_needs_a_repair_model():
    from astabench.evals.paper_finder import paper_finder_utils as utils

    answer = json.dumps(
        {"output": {"results": [{"paper_id": "42", "markdown_evidence": "text"}]}}
    )
    state = SimpleNamespace(output=SimpleNamespace(completion=answer))
    with patch.object(utils, "get_model") as lookup:
        parsed = await utils.get_model_json_output(state)
        lookup.assert_not_called()

        state.output.completion = "invalid JSON"
        generate = AsyncMock(return_value=SimpleNamespace(completion=answer))
        lookup.return_value.generate = generate
        assert await utils.get_model_json_output(state) == parsed
        lookup.assert_called_once_with("openai/gpt-4o-2024-11-20")
        generate.assert_awaited_once_with(
            utils.parse_result_prompt.format(previous_answer="invalid JSON")
        )
