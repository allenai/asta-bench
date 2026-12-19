import asyncio
import json
from types import SimpleNamespace

import pytest
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import Target

from astabench.evals.arxivdigestables.task import score_tables


def _mock_model(*replies: str):
    name = "mockllm/model"
    outputs = [ModelOutput.from_content(name, reply) for reply in replies]
    return get_model(name, custom_outputs=outputs, memoize=False)


# Regression cases from @upascal's reproduction in allenai/asta-bench#171.
@pytest.mark.parametrize(
    "replies, expected",
    [
        (["True."], 1.0),
        (["False."], 0.0),
        (["Unknown. It cannot be determined whether this is true or false."], 0.0),
        (["False. It is not true that the paper uses method B."], 0.0),
        (["False. The claim is untrue."], 0.0),
        (["Untrue."], 0.0),
        (["Trueish."], 0.0),
        (["True-ish."], 0.0),
        (["True/False: False."], 0.0),
        (["!true"], 0.0),
        ([""], 0.0),
        (['"True." It follows from the table.'], 1.0),
        (["  **TRUE**. The table agrees.", "False. Not true.", "Unknown."], 1 / 3),
    ],
)
def test_score_tables_uses_leading_verdict(replies: list[str], expected: float) -> None:
    cell = {"paper_id": "1", "column_name": "Method", "cell_value": "A"}
    table = json.dumps({"cell_values": [cell]})
    state = SimpleNamespace(output=SimpleNamespace(completion=table))
    statements = [f"{i}. Claim about paper 1." for i in range(1, len(replies) + 1)]
    score = score_tables(
        _mock_model("1. Paper 1 uses method A."), _mock_model(*replies)
    )

    result = asyncio.run(score(state, Target("\n".join(statements))))

    assert result.value == pytest.approx(expected)
    assert result.answer == table
    assert json.loads(result.explanation) == [
        {"statement": statement, "supported": reply.lower()}
        for statement, reply in zip(statements, replies)
    ]
