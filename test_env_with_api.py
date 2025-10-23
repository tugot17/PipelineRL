"""Test the Countdown environment via SGLang OpenAI API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from openai import OpenAI

# from alpha_rl.envs import Mode
# from examples.countdown.env import CountdownEnv


def main():
    idx = 1

    # env = CountdownEnv(mode=Mode.RL, num_train=50_000, num_eval=0)
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="EMPTY")

    nums = [12, 24, 7, 20]
    target = 20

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

    # messages, state = env.reset(idx)
# 
    # print(f"Target: {state['target']}")
    # print(f"Numbers: {state['nums']}\n")
    # print("=" * 80)

    response = client.chat.completions.create(
        model="Qwen/Qwen3-4B",
        messages=messages,
        max_tokens=8096,
        top_p=0.95,
        temperature=0.7,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )

    output = response.choices[0].message.content
    print(f"Model output:\n{output}\n")
    print("=" * 80)

    # reward = env.compute_reward_from_state(output, state)
    # components = state.get("reward_components", {})
    # print(f"\nReward: {reward:.3f}")
    # print(f"Components: {components}")


if __name__ == "__main__":
    main()
