import json
import math
from types import SimpleNamespace

import pytest

from src.evaluation.evaluate import (
    bleu,
    cosine_similarity,
    is_abstention_only,
    judge_faithfulness,
    rouge_l,
    rouge_n,
)


def test_overlap_metrics_score_exact_match_as_one():
    text = "Rewards on Swiggy and Amazon"

    assert rouge_n(text, text, 1) == 1
    assert rouge_n(text, text, 2) == 1
    assert rouge_l(text, text) == 1
    assert bleu(text, text) == 1


def test_overlap_metrics_handle_disjoint_text():
    assert rouge_n("airport travel", "cashback shopping", 1) == 0
    assert rouge_l("airport travel", "cashback shopping") == 0
    assert bleu("airport travel", "cashback shopping") < 0.1


def test_cosine_similarity_handles_orthogonal_vectors():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_faithfulness_uses_claim_support_judgments():
    judge = SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(
            content=json.dumps({
                "claims": [
                    {"claim": "Claim supported by context", "supported": True},
                    {"claim": "Claim not in context", "supported": False},
                ]
            })
        )
    )

    faithfulness, hallucination_rate, claims = judge_faithfulness(
        judge, "Answer", "Context"
    )

    assert faithfulness == 0.5
    assert hallucination_rate == 0.5
    assert len(claims) == 2


def test_faithfulness_reports_no_claims_without_hallucinations():
    judge = SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(content='{"claims":[]}')
    )

    assert judge_faithfulness(judge, "No answer", "Context") == (1.0, 0.0, [])


def test_faithfulness_excludes_abstention_without_calling_judge():
    judge = SimpleNamespace(
        invoke=lambda prompt: pytest.fail("Abstention should not be judged")
    )

    answer = (
        "The information available for this card does not mention airport transfers."
    )
    assert is_abstention_only(answer)
    assert judge_faithfulness(judge, answer, "Card context") == (1.0, 0.0, [])


def test_abstention_detector_does_not_skip_product_claims():
    answer = (
        "The context does not mention airport transfers, but the card offers cashback."
    )

    assert not is_abstention_only(answer)


def test_faithfulness_rejects_malformed_judge_output():
    judge = SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(content='{"claims":[{}]}')
    )

    with pytest.raises(TypeError, match="Each judged claim"):
        judge_faithfulness(judge, "Answer", "Context")


def test_cosine_similarity_is_one_for_identical_vectors():
    assert math.isclose(cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0)
