"""Countdown Numbers Game - using Countdown-Tasks-3to4 dataset.

Task: Given a target number and 3-4 numbers, use arithmetic operations (+, -, *, /)
to reach the target. This is the classic "Countdown Numbers Game".

Dataset: Jiayi-Pan/Countdown-Tasks-3to4
"""

import re
import time
from typing import Any

import aiohttp
from datasets import load_dataset as hf_load_dataset
from omegaconf import DictConfig
from pydantic import BaseModel
from tapeagents.core import Prompt
from tapeagents.llms.trainable import TrainableLLM

from pipelinerl.async_llm import llm_async_generate, make_training_text
from pipelinerl.rollouts import BaseMetrics, RolloutResult


class CountdownMetrics(BaseMetrics):
    """Extended metrics for Countdown task with reward component breakdown."""
    format_correct: float  # Has proper <think> and <answer> tags
    valid_numbers: float   # Uses valid numbers from available list
    equation_correct: float  # Equation evaluates correctly (LHS = RHS)
    target_correct: float   # Result equals the target


def load_problems(dataset_names: list[str]) -> list[dict[str, Any]]:
    """Load Countdown problems from HuggingFace dataset.

    Args:
        dataset_names: List of dataset names. For countdown, expects ["train"] or ["test"].

    Returns:
        List of problem dictionaries with keys: target, nums, dataset
    """
    print("Loading Countdown dataset: Jiayi-Pan/Countdown-Tasks-3to4")

    # Load with download_mode="force_redownload" to avoid cached metadata issues
    try:
        dataset = hf_load_dataset(
            "Jiayi-Pan/Countdown-Tasks-3to4",
            split="train",
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"Failed to load dataset with error: {e}")
        print("Attempting to load with force redownload...")
        dataset = hf_load_dataset(
            "Jiayi-Pan/Countdown-Tasks-3to4",
            split="train",
            download_mode="force_redownload",
            trust_remote_code=True,
        )

    problems = []

    for dataset_name in dataset_names:
        if dataset_name == "train":
            # Use first 10000 examples for training
            subset_size = min(10000, len(dataset))
            subset = dataset.select(range(subset_size))
        elif dataset_name == "test":
            # Use next 1000 examples for testing
            start_idx = 10000
            end_idx = min(11000, len(dataset))
            if start_idx >= len(dataset):
                print(f"Warning: Not enough data for test set. Using empty test set.")
                subset = []
            else:
                subset = dataset.select(range(start_idx, end_idx))
        else:
            raise ValueError(f"Unknown dataset name: {dataset_name}. Use 'train' or 'test'.")

        if isinstance(subset, list):
            for example in subset:
                problems.append({
                    "target": int(example["target"]),
                    "nums": list(example["nums"]),
                    "dataset": dataset_name,
                })
        else:
            for example in subset:
                problems.append({
                    "target": int(example["target"]),
                    "nums": list(example["nums"]),
                    "dataset": dataset_name,
                })

    print(f"Loaded {len(problems)} countdown problems")
    return problems


async def generate_countdown_rollout(
    cfg: DictConfig,
    llm: TrainableLLM,
    problem: dict,
    session: aiohttp.ClientSession,
) -> RolloutResult:
    """Generate a rollout for the Countdown Numbers Game.

    Args:
        cfg: Configuration object
        llm: Language model for generation
        problem: Problem dict with keys: target, nums, dataset
        session: aiohttp session for async requests

    Returns:
        RolloutResult containing training texts, metrics, and latency
    """
    target = problem["target"]
    nums = problem["nums"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
                "You first think about the reasoning process in your mind "
                "and then provide the user with the answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Using the numbers {nums}, create an equation that equals {target}. "
                "You can use basic arithmetic operations (+, -, *, /) "
                "and each number can only be used once. "
                "Show your work in <think> </think> tags. "
                "Think maximally for 200 words no more. "
                "And return the final equation and answer in <answer> </answer> tags, "
                "for example <answer> (1 + 2) / 3 = 1 </answer>."
            ),
        }
    ]

    time_start = time.time()
    llm_call = await llm_async_generate(llm, Prompt(messages=messages), session)
    latency = time.time() - time_start
    output_text = llm_call.output.content

    # Compute reward with shaped components
    reward, reward_components = compute_reward(output_text, target, nums)

    # Create training text
    training_text = make_training_text(llm, llm_call)
    training_text.reward = reward

    # Build metrics with detailed component breakdown
    metrics = CountdownMetrics(
        reward=reward,
        success=float(reward_components["target_correct"] > 0.5),
        no_error=float(reward_components["equation_correct"] > 0.5),
        no_answer=float(reward_components["format_correct"] < 0.5),
        format_correct=reward_components["format_correct"],
        valid_numbers=reward_components["valid_numbers"],
        equation_correct=reward_components["equation_correct"],
        target_correct=reward_components["target_correct"],
    )

    return RolloutResult(
        training_texts=[training_text],
        metrics=metrics,
        latency=latency,
        dataset_name=problem["dataset"],
    )


def compute_reward(action: str, target: int, available_nums: list[int]) -> tuple[float, dict]:
    """Compute reward by validating the equation and checking correctness.

    Uses shaped rewards (partial credit) to provide learning signal:
    - 0.2: Has proper format (<think> and <answer> tags with = sign)
    - 0.2: Uses valid numbers from available list
    - 0.3: Equation evaluates correctly (LHS = RHS)
    - 0.3: Result equals the target

    Args:
        action: Model output text
        target: Target number to reach
        available_nums: List of available numbers

    Returns:
        Tuple of (total_reward, reward_components_dict)
    """
    # Extract answer
    answer_text = extract_answer(action)

    # Initialize reward components
    format_correct = 0.0
    valid_numbers = 0.0
    equation_correct = 0.0
    target_correct = 0.0

    # Check format: has <think> and <answer> tags with = sign
    has_think = "<think>" in action and "</think>" in action
    has_answer = "<answer>" in answer_text or "</answer>" in action
    has_equals = "=" in answer_text
    if has_think and has_answer and has_equals:
        format_correct = 1.0

    try:
        if "=" in answer_text:
            # Split equation and claimed result
            parts = answer_text.split("=")
            if len(parts) >= 2:
                equation_part = parts[0].strip()
                claimed_result_str = parts[-1].strip()

                # Extract claimed result
                result_numbers = re.findall(r"-?\d+\.?\d*", claimed_result_str)
                if result_numbers:
                    claimed_result = float(result_numbers[0])

                    # Validate numbers used
                    valid_numbers = validate_numbers_used(equation_part, available_nums)

                    # Evaluate equation
                    actual_result = safe_eval(equation_part)

                    if actual_result is not None:
                        # Check if equation is mathematically correct
                        if abs(actual_result - claimed_result) < 1e-5:
                            equation_correct = 1.0

                        # Check if result equals target
                        if abs(actual_result - target) < 1e-5:
                            target_correct = 1.0

    except Exception:
        pass  # Keep current reward values

    # Shaped reward: give partial credit for each component
    reward = (
        0.2 * format_correct
        + 0.2 * valid_numbers
        + 0.3 * equation_correct
        + 0.3 * target_correct
    )

    reward_components = {
        "total_reward": reward,
        "format_correct": format_correct,
        "valid_numbers": valid_numbers,
        "equation_correct": equation_correct,
        "target_correct": target_correct,
    }

    return reward, reward_components


def extract_answer(text: str) -> str:
    """Extract the final answer from the response.

    Looks for content inside <answer>...</answer>. If multiple exist, takes the LAST one.
    Falls back to content after </think>.

    Args:
        text: Model output text

    Returns:
        Extracted answer string
    """
    answer_matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if answer_matches:
        return answer_matches[-1].strip()

    think_end = text.find("</think>")
    if think_end != -1:
        answer = text[think_end + len("</think>") :].strip()
    else:
        answer = text.strip()

    return answer


def safe_eval(expression: str) -> float | None:
    """Safely evaluate a mathematical expression.

    Only allows numbers, basic operators (+, -, *, /), parentheses, and whitespace.

    Args:
        expression: Mathematical expression string

    Returns:
        Float result if valid, None if invalid or error
    """
    # Remove whitespace
    expression = expression.replace(" ", "")

    # Only allow safe characters: digits, operators, parentheses, decimal point
    allowed_chars = set("0123456789+-*/(). ")
    if not all(c in allowed_chars for c in expression):
        return None

    try:
        # Use eval in a restricted namespace (no builtins)
        result = eval(expression, {"__builtins__": {}}, {})
        return float(result)
    except Exception:
        return None


def validate_numbers_used(equation: str, available_nums: list[int]) -> float:
    """Check if numbers used in equation are valid.

    Each number in available_nums can be used at most once.

    Args:
        equation: Mathematical expression string
        available_nums: List of available numbers

    Returns:
        1.0 if valid, 0.0 if invalid
    """
    # Extract all numbers from equation
    used_nums = re.findall(r"\d+", equation)
    used_nums = [int(n) for n in used_nums]

    # Create a copy of available numbers to track usage
    available_copy = available_nums.copy()

    # Check each used number
    for num in used_nums:
        if num in available_copy:
            available_copy.remove(num)  # Use it once
        else:
            return 0.0  # Number not available or used too many times

    return 1.0
