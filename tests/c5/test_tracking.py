
"""Unit tests for TalentFlow AI experiment tracking."""

import hashlib
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from mlops.config import config
from mlops.tracking import TrackingManager


@pytest.fixture
def tracker():
    return TrackingManager()


def test_valid_metrics(tracker):
    metrics = {
        "latency_seconds": 43.208,
        "input_tokens": 62,
        "output_tokens": 105,
        "tokens_per_second": 4.08,
    }

    assert tracker.validate_metrics(metrics) == metrics


@pytest.mark.parametrize("name", [
    "resume_text",
    "candidate_name",
    "prompt",
    "response",
    "password",
])
def test_reject_private_fields(tracker, name):
    with pytest.raises(ValueError):
        tracker.validate_metrics({name: "private"})


@pytest.mark.parametrize("value", [
    -1,
    float("nan"),
    float("inf"),
])
def test_invalid_numeric_metrics(tracker, value):
    with pytest.raises(ValueError):
        tracker.validate_metrics({
            "latency_seconds": value
        })


@pytest.mark.parametrize("value", [
    "43.208",
    True,
    None,
])
def test_non_numeric_metrics(tracker, value):
    with pytest.raises(TypeError):
        tracker.validate_metrics({
            "latency_seconds": value
        })


def test_empty_metrics(tracker):
    with pytest.raises(ValueError):
        tracker.validate_metrics({})


def test_invalid_metrics_type(tracker):
    with pytest.raises(TypeError):
        tracker.validate_metrics([])


def test_valid_rate(tracker):
    assert tracker.validate_metrics({
        "task_success_rate": 0.85
    }) == {"task_success_rate": 0.85}


def test_invalid_rate(tracker):
    with pytest.raises(ValueError):
        tracker.validate_metrics({
            "task_success_rate": 1.5
        })


@pytest.mark.parametrize("split", [
    "development",
    "test",
])
def test_dataset_hash(tracker, split):

    path = {
        "development": config.development_dataset,
        "test": config.test_dataset,
    }[split]

    expected = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert tracker.get_dataset_hash(split) == expected


def test_invalid_dataset_split(tracker):
    with pytest.raises(ValueError):
        tracker.get_dataset_hash("unknown")


def test_git_version_failure(tracker):

    with patch(
        "mlops.tracking.subprocess.check_output",
        side_effect=subprocess.CalledProcessError(
            128, "git"
        ),
    ):
        assert tracker.get_git_version() == "unknown"


def test_git_dirty_failure(tracker):

    with patch(
        "mlops.tracking.subprocess.check_output",
        side_effect=subprocess.CalledProcessError(
            128, "git"
        ),
    ):
        assert tracker.is_git_dirty() == "unknown"


def test_git_clean(tracker):

    with patch(
        "mlops.tracking.subprocess.check_output",
        return_value="",
    ):
        assert tracker.is_git_dirty() is False


def test_git_dirty(tracker):

    with patch(
        "mlops.tracking.subprocess.check_output",
        return_value="?? new_file.py",
    ):
        assert tracker.is_git_dirty() is True


def test_mlflow_available(tracker):

    with patch.object(
        tracker.client,
        "search_experiments",
        return_value=[MagicMock()],
    ):
        result = tracker.health_check()

    assert result["status"] == "ready"
    assert result["mlflow_available"] is True
    assert result["experiment_count"] == 1


def test_mlflow_unavailable(tracker):

    with patch.object(
        tracker.client,
        "search_experiments",
        side_effect=ConnectionError("Unavailable"),
    ):
        result = tracker.health_check()

    assert result["status"] == "unavailable"
    assert result["mlflow_available"] is False


def test_log_llm_run(tracker):

    metrics = {
        "latency_seconds": 43.208,
        "output_tokens": 105,
    }

    with patch("mlops.tracking.mlflow") as mock_mlflow:

        mock_mlflow.set_experiment.return_value.experiment_id = "1"

        mock_run = (
            mock_mlflow.start_run
            .return_value.__enter__.return_value
        )

        mock_run.info.run_id = "test-run-id"

        run_id = tracker.log_llm_run(
            metrics,
            split="development",
        )

        assert run_id == "test-run-id"

        mock_mlflow.log_metrics.assert_called_once_with(
            metrics
        )

        parameters = (
            mock_mlflow.log_params.call_args.args[0]
        )

        assert parameters["model_name"] == "llama3.1:8b"
        assert parameters["dataset_split"] == "development"
        assert len(parameters["dataset_sha256"]) == 64

        tags = mock_mlflow.set_tags.call_args.args[0]

        assert tags["personal_data_logged"] == "false"
        assert tags["prompts_logged"] == "false"
        assert tags["responses_logged"] == "false"
