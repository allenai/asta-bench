"""Timed-out or crashed instances must score 0.0, not leave the variable metrics."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
from inspect_ai.scorer import SampleScore, Target
from inspect_ai.solver import TaskState

from astabench.evals.code_diagnostics import task as cd_task

ANNOTATED = {"target_variables": ["x"], "executable_variables": ["x"], "doc_id": "d"}
UNANNOTATED = {"target_variables": [], "executable_variables": [], "doc_id": "d"}


class _FailingSandbox:
    def __init__(self, exc: Exception):
        self.exc = exc

    async def write_file(self, path, contents):
        pass

    async def exec(self, *args, **kwargs):
        raise self.exc


class _OkSandbox:
    """Pretends the sandboxed run succeeded and the model got `x` right."""

    async def write_file(self, path, contents):
        pass

    async def exec(self, *args, **kwargs):
        class _Out:
            stderr = ""

        return _Out()

    async def read_file(self, path):
        return json.dumps(
            dict(
                solution_exec=True,
                model_exec=True,
                solution_out="1",
                model_out="1",
                solution_err=None,
                model_err=None,
                variable_eq=[["x", True]],
                has_variable=[["x", True]],
            )
        )


def _state(metadata: dict) -> TaskState:
    model_name = ModelName("mockllm/model")
    return TaskState(
        model=model_name,
        sample_id="1",
        epoch=1,
        input="q",
        messages=[ChatMessageUser(content="q")],
        target=Target(target="x = 1"),
        choices=None,
        output=ModelOutput.from_content(model=str(model_name), content="x = 1"),
        metadata=metadata,
    )


def _score(sandbox_env, metadata: dict) -> SampleScore:
    scorer = cd_task.diagnostic_score()
    with patch.object(cd_task, "sandbox", return_value=sandbox_env):
        score = asyncio.run(scorer(_state(metadata), Target(target="x = 1")))
    return SampleScore(score=score)


def test_timeout_on_annotated_instance_scores_zero() -> None:
    score = _score(_FailingSandbox(TimeoutError()), ANNOTATED).score
    assert score.value["var_eval"] == 0.0
    assert score.value["var_eq_eval"] == 0.0
    assert score.value["model_exec"] == 0.0


def test_crash_on_annotated_instance_scores_zero() -> None:
    score = _score(_FailingSandbox(RuntimeError("boom")), ANNOTATED).score
    assert score.value["var_eval"] == 0.0
    assert score.value["var_eq_eval"] == 0.0


def test_timeout_on_unannotated_instance_stays_out_of_variable_metrics() -> None:
    score = _score(_FailingSandbox(TimeoutError()), UNANNOTATED).score
    assert score.value["var_eval"] == -1.0
    assert score.value["var_eq_eval"] == -1.0


def test_timeout_lowers_variable_metrics() -> None:
    """Right on one annotated instance + timeout on the other is 0.5, not 1.0."""
    scores = [
        _score(_OkSandbox(), ANNOTATED),
        _score(_FailingSandbox(TimeoutError()), ANNOTATED),
    ]
    assert cd_task.variable_acc()(scores) == 0.5
    assert cd_task.variable_equality_acc()(scores) == 0.5
