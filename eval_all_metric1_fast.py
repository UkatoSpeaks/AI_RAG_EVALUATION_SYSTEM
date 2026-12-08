import json
import os
from dotenv import load_dotenv

# Groq free tier allows ~1000 output tokens/min; retry 429s with waits long enough for the window to reset
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "10")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "60")
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.models import LocalModel
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

load_dotenv()

# Judge model: Groq via its OpenAI-compatible API (deepeval defaults to OpenAI otherwise)
judge = LocalModel(
    model="qwen/qwen3.8-27b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    # qwen's thinking tokens blow the 1000 output-tokens/min limit and truncate the JSON
    generation_kwargs={
        "reasoning_effort": "none",
        "max_tokens": 800,
        "response_format": {"type": "json_object"},
    },
)


with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]


questions_test = []

for result in results:
    context = result["context"]
    retrieval_context = [context] if isinstance(context, str) else context

    questions_test.append(LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=retrieval_context
    ))


# output key -> metric; all test cases and metrics run concurrently in one evaluate() call
metrics = {
    "answer_relevancy": AnswerRelevancyMetric(threshold=0.7, model=judge),
    "faithfulness": FaithfulnessMetric(threshold=0.7, model=judge),
    "context_relevancy": ContextualRelevancyMetric(threshold=0.7, model=judge),
    "correctness": GEval(
        name="Correctness",
        model=judge,
        criteria=(
            "Determine whether the actual output is factually correct based on the expected output"
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        threshold=0.7
    ),
}


print(f"Evaluating {len(questions_test)} test cases...")

evaluation_results = evaluate(
    test_cases=questions_test,
    metrics=list(metrics.values()),
    # shortcut: low concurrency to stay near Groq's free-tier rate limit; raise it on a paid tier
    async_config=AsyncConfig(max_concurrent=5),
    cache_config=CacheConfig(
        use_cache=False,
        write_cache=False
    )
)


# key -> deepeval's metric name, used to find each score in the results
names = {key: metric.__name__ for key, metric in metrics.items()}

evaluated_results = [None] * len(results)

# async runs can finish out of order; index is the test case's position in questions_test
for test_result in evaluation_results.test_results:
    scores = {m.name: m.score for m in test_result.metrics_data or []}
    evaluated_results[test_result.index] = {
        **results[test_result.index],
        **{key: scores.get(name) for key, name in names.items()}
    }

assert None not in evaluated_results, "some test cases came back without results"


with open("evaluated_results1_fast.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result) + "\n")

print("\n Done! Results saved to evaluated_results1_fast.jsonl")
