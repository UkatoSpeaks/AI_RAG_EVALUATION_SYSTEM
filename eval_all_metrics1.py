import json
import os
from dotenv import load_dotenv

# Groq free tier allows ~1000 output tokens/min; retry 429s with waits long enough for the window to reset
os.environ.setdefault("DEEPEVAL_RETRY_MAX_ATTEMPTS", "10")
os.environ.setdefault("DEEPEVAL_RETRY_CAP_SECONDS", "60")
from deepeval.models import LocalModel
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric, GEval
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


evaluated_results = []


for i, result in enumerate(results, start=1):
    print(f"\nEvaluating test {i}/{len(results)}")

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=result["context"]
    )

    answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model=judge)
    faithfulness = FaithfulnessMetric(threshold=0.7, model=judge)
    context_relevancy = ContextualRelevancyMetric(threshold=0.7, model=judge)
    correctness = GEval(
        name="Correctness",
        model=judge,
        criteria=(
            "Determine whether the actual output is factually correct based on the expected output"
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ]
    )

    answer_relevancy.measure(test_case)
    faithfulness.measure(test_case)
    context_relevancy.measure(test_case)
    correctness.measure(test_case)

    evaluated_result={
        **result,
        "answer_relevancy":answer_relevancy.score,
        "faithfulness":faithfulness.score,
        "context_relevancy":context_relevancy.score,
        "correctness":correctness.score
    }

    evaluated_results.append(evaluated_result)

    print("Answer Relevancy:", answer_relevancy.score)
    print("Faithfulness:", faithfulness.score )
    print("Context Relevancy:", context_relevancy.score)
    print("Correctness:", correctness.score)


with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result)+"\n")

print("\n Done! Results saved to evaluated_results1.jsonl")