"""Run a real LLM smoke test and track sanitized performance metrics."""

from __future__ import annotations

import argparse
import json

from mlops.tracking import get_tracking_manager
from src.assistant.config import config as assistant_config
from src.assistant.llm import get_llm_manager


def main() -> None:
    parser = argparse.ArgumentParser(description="TalentFlow AI LLM smoke test")
    parser.add_argument(
        "--model",
        type=str,
        default=assistant_config.model_name,
        help="Ollama model name to test.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Skip MLflow logging.",
    )
    args = parser.parse_args()

    llm = get_llm_manager(model_name=args.model)
    tracker = get_tracking_manager()

    health = llm.health_check()
    if health["status"] != "ready":
        raise RuntimeError(
            f"Ollama is unavailable or model '{args.model}' is missing: {health}"
        )

    model_info = llm.get_model_info()
    print("OLLAMA OK:", json.dumps(model_info, ensure_ascii=False))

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

    print("\nLLM RESULT (metrics only):")
    metric_names = (
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tokens_per_second",
    )
    metrics = {
        name: result[name]
        for name in metric_names
        if result.get(name) is not None
    }
    print(json.dumps({"model": result["model"], **metrics}, indent=2, ensure_ascii=False))

    if not args.no_mlflow:
        status = tracker.log_benchmark_run(
            metrics=metrics,
            split="development",
            model_name=args.model,
            model_config=llm.config,
            model_info=model_info,
            run_name=f"smoke-test-{args.model}",
        )
        print("\nMLFLOW STATUS:", json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()
