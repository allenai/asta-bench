"""The adjusted-F1 "rank" term must follow the agent's ranking.

`get_llm_relevance` builds its judgements dict from reference judgements first
and freshly judged papers second; `calc_adjusted_f1` reads `.values()` as the
ranked list for nDCG. These tests check that the order of that dict is the
order of `output.results`, whatever order the judgements arrived in.
"""

import os
from unittest.mock import AsyncMock, patch

import pytest

# paper_finder_utils builds an OpenAI model object at import time; no request
# is made in these tests (every judging call is patched below). The dummy key
# is set only for the import so other tests' key-based skips are unaffected.
with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-not-used"}):
    from astabench.evals.paper_finder import eval as pf
    from astabench.evals.paper_finder.datamodel import (
        BroadScorerCriteria,
        ExpectedAgentOutput,
        SingleResult,
    )
    from astabench.evals.paper_finder.relevance import (
        Relevance,
        bench_rj_2_pf_rj,
    )


def _output(ranked_ids: list[str]) -> ExpectedAgentOutput:
    return ExpectedAgentOutput(
        query_id="q",
        results=[
            SingleResult(paper_id=pid, markdown_evidence="evidence")
            for pid in ranked_ids
        ],
    )


_METRIC = BroadScorerCriteria(
    known_to_be_good=[], known_to_be_bad=[], relevance_criteria=[]
)


PERFECT = Relevance.PERFECT.value
NOT_RELEVANT = Relevance.NOT_RELEVANT.value


async def _judgements(ranked_ids, truth, reference_ids):
    reference = {pid: truth[pid] for pid in reference_ids}
    fresh = {pid: v for pid, v in truth.items() if pid not in reference}
    with (
        patch.object(
            pf, "get_normalizer_references", return_value=({}, {"q": reference})
        ),
        patch.object(pf, "load_relevance_judgement", AsyncMock(return_value=fresh)),
        patch.object(pf, "update_references", AsyncMock()),
    ):
        return await pf.get_llm_relevance(_output(ranked_ids), _METRIC)


def _rank(judgements):
    return pf.lower_bound_corrected_ndcg(
        [bench_rj_2_pf_rj[v] for v in judgements.values()]
    )["rank"]


@pytest.mark.asyncio
async def test_judgements_follow_agent_ranking():
    ranked = ["p1", "p2", "p3", "p4"]
    truth = {"p1": PERFECT, "p2": PERFECT, "p3": NOT_RELEVANT, "p4": NOT_RELEVANT}
    judgements = await _judgements(ranked, truth, reference_ids=["p3", "p4"])
    assert list(judgements) == ranked


@pytest.mark.asyncio
async def test_ideal_ranking_scores_one_when_irrelevant_papers_have_references():
    # Relevant papers first: the ideal ranking. The two irrelevant papers
    # already have reference judgements, so they reach the dict first.
    truth = {"p1": PERFECT, "p2": PERFECT, "p3": NOT_RELEVANT, "p4": NOT_RELEVANT}
    judgements = await _judgements(
        ["p1", "p2", "p3", "p4"], truth, reference_ids=["p3", "p4"]
    )
    assert _rank(judgements) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_worst_ranking_is_not_rescued_by_reference_order():
    # Irrelevant papers first: the worst ranking. The relevant papers have
    # reference judgements, so before the fix they were read as ranked first.
    truth = {"p3": NOT_RELEVANT, "p4": NOT_RELEVANT, "p1": PERFECT, "p2": PERFECT}
    judgements = await _judgements(
        ["p3", "p4", "p1", "p2"], truth, reference_ids=["p1", "p2"]
    )
    assert _rank(judgements) < 1.0
