import argparse
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.config.settings import (
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EXCEL_DATA_PATH,
    OLLAMA_BASE_URL,
)
from src.ingestion.excel_loader import load_excel
from src.rag.chain import ask_question_with_context

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES_PATH = PROJECT_ROOT / "data" / "evaluation" / "test_cases.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "rag_evaluation_results.json"
TOKEN_PATTERN = re.compile(r"\w+|₹|%", re.UNICODE)
ABSTENTION_PATTERN = re.compile(
    r"\b(?:does not|doesn't|do not|don't)\s+(?:mention|specify|confirm|list)\b"
    r"|\b(?:not specified|not available|not mentioned|not enough information|"
    r"insufficient information)\b",
    re.IGNORECASE,
)
PRODUCT_CLAIM_PATTERN = re.compile(
    r"\b(?:offers?|provides?|includes?|earns?|waives?|gives?|gets?|has)\b",
    re.IGNORECASE,
)

FAITHFULNESS_PROMPT = """\
Judge whether each factual claim in the answer is supported by the context.
Treat only the supplied context as evidence. Do not use outside knowledge.
Evaluate only statements made in the answer; never list facts that appear only
in the context. Count only factual assertions about card products or benefits.
Ignore greetings, opinions, and abstentions such as "the context does not mention
this" or "the information is not specified". If the answer only abstains, return
an empty claims list.
Return a JSON object with this exact shape:
{{"claims":[{{"claim":"claim text","supported":true}}]}}
Use one entry for every factual claim. Return an empty claims list if there are no
factual claims. Do not include markdown or any text outside the JSON object.

Context:
{context}

Answer:
{answer}
"""

METRIC_NAMES = (
    "semantic_similarity",
    "context_similarity",
    "faithfulness",
    "hallucination_rate",
    "rouge_1",
    "rouge_2",
    "rouge_l",
    "bleu",
)


def tokenize(text):
    return TOKEN_PATTERN.findall(text.casefold())


def cosine_similarity(left, right):
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot_product / (left_norm * right_norm)


def ngram_counts(tokens, order):
    return Counter(
        tuple(tokens[index:index + order])
        for index in range(len(tokens) - order + 1)
    )


def rouge_n(candidate, reference, order):
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    candidate_ngrams = ngram_counts(candidate_tokens, order)
    reference_ngrams = ngram_counts(reference_tokens, order)
    candidate_count = sum(candidate_ngrams.values())
    reference_count = sum(reference_ngrams.values())
    if not candidate_count or not reference_count:
        return float(candidate_count == reference_count)
    overlap = sum((candidate_ngrams & reference_ngrams).values())
    precision = overlap / candidate_count
    recall = overlap / reference_count
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_l(candidate, reference):
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return float(candidate_tokens == reference_tokens)

    previous = [0] * (len(reference_tokens) + 1)
    for candidate_token in candidate_tokens:
        current = [0]
        for index, reference_token in enumerate(reference_tokens, start=1):
            if candidate_token == reference_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current

    overlap = previous[-1]
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bleu(candidate, reference, max_order=4):
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return float(candidate_tokens == reference_tokens)

    log_precision_sum = 0.0
    effective_order = 0
    for order in range(1, max_order + 1):
        candidate_ngrams = ngram_counts(candidate_tokens, order)
        total = sum(candidate_ngrams.values())
        if not total:
            continue
        reference_ngrams = ngram_counts(reference_tokens, order)
        clipped_matches = sum(
            (candidate_ngrams & reference_ngrams).values()
        )
        precision = clipped_matches / total if clipped_matches else 0.1 / total
        log_precision_sum += math.log(precision)
        effective_order += 1

    brevity_penalty = (
        1.0
        if len(candidate_tokens) > len(reference_tokens)
        else math.exp(1 - len(reference_tokens) / len(candidate_tokens))
    )
    return brevity_penalty * math.exp(log_precision_sum / effective_order)


def is_abstention_only(answer):
    return bool(ABSTENTION_PATTERN.search(answer)) and not bool(
        PRODUCT_CLAIM_PATTERN.search(answer)
    )


def judge_faithfulness(judge, answer, context):
    if is_abstention_only(answer):
        return 1.0, 0.0, []

    response = judge.invoke(
        FAITHFULNESS_PROMPT.format(answer=answer, context=context)
    )
    result = json.loads(response.content)
    claims = result.get("claims") if isinstance(result, dict) else None
    if not isinstance(claims, list):
        raise TypeError("Faithfulness judge response must contain a claims list")

    for claim in claims:
        if (
            not isinstance(claim, dict)
            or not isinstance(claim.get("claim"), str)
            or not isinstance(claim.get("supported"), bool)
        ):
            raise TypeError(
                "Each judged claim must include text and a boolean supported value"
            )

    if not claims:
        return 1.0, 0.0, claims

    supported_count = sum(claim["supported"] for claim in claims)
    faithfulness = supported_count / len(claims)
    hallucination_rate = 1 - faithfulness
    return faithfulness, hallucination_rate, claims


def evaluate_case(case, reference_documents, embeddings, judge):
    answer, sources, retrieved_context = ask_question_with_context(
        case["question"]
    )
    reference_context = "\n\n".join(
        reference_documents[document_id]
        for document_id in case["expected_document_ids"]
    )

    answer_embedding, reference_embedding = embeddings.embed_documents(
        [answer, case["reference_answer"]]
    )
    semantic_similarity = cosine_similarity(
        answer_embedding, reference_embedding
    )
    if retrieved_context.strip() and reference_context.strip():
        retrieved_embedding, expected_embedding = embeddings.embed_documents(
            [retrieved_context, reference_context]
        )
        context_similarity = cosine_similarity(
            retrieved_embedding, expected_embedding
        )
    else:
        context_similarity = 0.0

    faithfulness, hallucination_rate, judged_claims = judge_faithfulness(
        judge, answer, retrieved_context
    )
    reference_answer = case["reference_answer"]
    metrics = {
        "semantic_similarity": semantic_similarity,
        "context_similarity": context_similarity,
        "faithfulness": faithfulness,
        "hallucination_rate": hallucination_rate,
        "rouge_1": rouge_n(answer, reference_answer, 1),
        "rouge_2": rouge_n(answer, reference_answer, 2),
        "rouge_l": rouge_l(answer, reference_answer),
        "bleu": bleu(answer, reference_answer),
    }

    return {
        "id": case["id"],
        "question": case["question"],
        "answer": answer,
        "reference_answer": reference_answer,
        "expected_document_ids": case["expected_document_ids"],
        "retrieved_document_ids": [
            source.get("document_id") for source in sources
        ],
        "judged_claims": judged_claims,
        "metrics": metrics,
    }


def load_cases(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Evaluation dataset must be a non-empty JSON list: {path}")
    required_keys = {
        "id",
        "question",
        "reference_answer",
        "expected_document_ids",
    }
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not required_keys.issubset(case):
            raise ValueError(
                f"Evaluation case {index} must include "
                f"{', '.join(sorted(required_keys))}"
            )
        if (
            not isinstance(case["expected_document_ids"], list)
            or not case["expected_document_ids"]
        ):
            raise ValueError(
                f"Evaluation case {case['id']} needs expected document IDs"
            )
    return cases


def run_evaluation(cases_path, output_path):
    cases = load_cases(cases_path)
    documents = load_excel(EXCEL_DATA_PATH)
    reference_documents = {
        document.metadata["document_id"]: document.page_content
        for document in documents
    }
    for case in cases:
        missing_ids = (
            set(case["expected_document_ids"]) - reference_documents.keys()
        )
        if missing_ids:
            raise ValueError(
                f"Unknown expected document IDs for {case['id']}: "
                f"{', '.join(sorted(missing_ids))}"
            )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    judge = ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
        base_url=OLLAMA_BASE_URL,
        format="json",
    )
    case_results = [
        evaluate_case(case, reference_documents, embeddings, judge)
        for case in cases
    ]
    aggregate = {
        metric: statistics.fmean(
            result["metrics"][metric] for result in case_results
        )
        for metric in METRIC_NAMES
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "collection": COLLECTION_NAME,
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "evaluation_cases": len(case_results),
        "aggregate_metrics": aggregate,
        "cases": case_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG answers against a separate reference dataset."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to the JSON evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path where the metrics report will be written.",
    )
    args = parser.parse_args()

    report = run_evaluation(args.cases, args.output)
    print(json.dumps(report["aggregate_metrics"], indent=2))
    print(f"Detailed report written to {args.output}")


if __name__ == "__main__":
    main()
