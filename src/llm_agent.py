from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import Observation
from .pddl_loader import load_task
from .prompts import (
    FEEDBACK_MODES,
    PROMPT_MODES,
    render_full_natural_language_feedback_prompt,
    render_full_natural_language_initial_prompt,
)


class OpenAIChatAgent:
    def __init__(
        self,
        *,
        domain_path: str | Path,
        problem_path: str | Path,
        model: str = "gpt-5",
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        max_output_tokens: int = 64,
        prompt_mode: str = "full_natural_language",
        include_recent_valid_moves: bool = False,
        feedback_mode: str = "baseline",
        task: Any | None = None,
        client: Any | None = None,
    ) -> None:
        if prompt_mode not in PROMPT_MODES:
            raise ValueError(f"Unknown prompt mode: {prompt_mode}")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(f"Unknown feedback mode: {feedback_mode}")
        self.domain_path = Path(domain_path)
        self.problem_path = Path(problem_path)
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.prompt_mode = prompt_mode
        self.include_recent_valid_moves = include_recent_valid_moves
        self.feedback_mode = feedback_mode
        self.task = task
        self.client = client if client is not None else self._default_client()
        self.last_prompt: str | None = None
        self.last_response: Any | None = None
        self.last_metadata: dict[str, Any] | None = None

    @property
    def requires_goal_distance(self) -> bool:
        return self.prompt_mode == "natural_language_algorithm"

    @property
    def model_config(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "prompt_mode": self.prompt_mode,
            "include_recent_valid_moves": self.include_recent_valid_moves,
            "feedback_mode": self.feedback_mode,
            **({"algorithm_move_counter": "goal_distance"} if self.requires_goal_distance else {}),
        }

    def next_action(self, observation: Observation) -> str | None:
        turn_prompt = self._render_prompt(observation)
        self.last_prompt = turn_prompt
        api_parameters = {
            "model": self.model,
            "input": turn_prompt,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            api_parameters["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            api_parameters["reasoning"] = {"effort": self.reasoning_effort}

        api_response = self.client.responses.create(**api_parameters)
        self.last_response = api_response
        self.last_metadata = response_metadata(api_response)
        move_text = getattr(api_response, "output_text", None)
        if move_text is None:
            return ""
        return move_text.strip()

    def _render_prompt(self, observation: Observation) -> str:
        if observation.previous_result is None:
            return render_full_natural_language_initial_prompt(
                current_state=observation.current_state,
                goal=observation.goal,
                prompt_mode=self.prompt_mode,
                initial_distance_to_goal=observation.initial_distance_to_goal,
                current_distance_to_goal=observation.distance_to_goal,
            )

        return render_full_natural_language_feedback_prompt(
            previous_action_text=observation.previous_action_text or "",
            parsed_action=observation.previous_parsed_action,
            step_result=observation.previous_result,
            current_state=observation.current_state,
            goal=observation.goal,
            repeated_invalid_action=observation.previous_repeated_invalid_action,
            prompt_mode=self.prompt_mode,
            recent_valid_moves=observation.recent_valid_moves if self.include_recent_valid_moves else None,
            feedback_mode=self.feedback_mode,
        )

    def _task(self) -> Any:
        if self.task is None:
            self.task = load_task(self.domain_path, self.problem_path)
        return self.task

    @staticmethod
    def _default_client():
        from openai import OpenAI

        return OpenAI()


def response_metadata(response: Any) -> dict[str, Any]:
    usage = _jsonable(getattr(response, "usage", None))
    return {
        "provider": "openai",
        "response_id": _jsonable(getattr(response, "id", None)),
        "status": _jsonable(getattr(response, "status", None)),
        "incomplete_details": _jsonable(getattr(response, "incomplete_details", None)),
        "usage": _normalize_usage(usage),
        "output": _jsonable(getattr(response, "output", None)),
    }


def _normalize_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "raw": usage,
    }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "__dict__"):
        return _jsonable(
            {
                key: item
                for key, item in vars(value).items()
                if not key.startswith("_")
            }
        )
    return str(value)
