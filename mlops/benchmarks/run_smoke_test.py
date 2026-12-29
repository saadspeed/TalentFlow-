
"""Run a real LLM inference and track its metrics."""

import json

from src.assistant.llm import get_llm_manager
from mlops.tracking import get_tracking_manager


def main():

    llm = get_llm_manager()
    tracker = get_tracking_manager()

    # Check services
    if llm.health_check()["status"] != "ready":
        raise RuntimeError("Ollama is unavailable.")

    if tracker.health_check()["status"] != "ready":
        raise RuntimeError("MLflow is unavailable.")

    print("OLLAMA OK")
    print("MLFLOW OK")

    # Real LLM inference
    question = (
        "Explique en deux phrases comment un assistant "
        "IA peut aider un recruteur."
    )

    system_prompt = (
        "Tu es TalentFlow AI, un assistant RH professionnel. "
        "Reponds en francais de maniere concise. "
        "La decision finale appartient au recruteur."
    )

    print("\nGenerating response...")

    result = llm.generate(question, system_prompt)

    print("\nLLM RESULT:")
    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
    ))

    # Extract numeric performance metrics only
    metric_names = (
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tokens_per_second",
    )

    metrics = {
        name: result[name]
        for name in metric_names
    }

    # Store metrics in MLflow
    run_id = tracker.log_llm_run(metrics=metrics)

    if run_id is None:
        raise RuntimeError("MLflow tracking is disabled.")

    print("\nMLFLOW RUN ID:", run_id)
    print("EXPERIMENT LOGGED SUCCESSFULLY")


if __name__ == "__main__":
    main()
