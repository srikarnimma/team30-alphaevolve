"""Prompt samplers for AlphaEvolve.

The official TemplatePromptSampler fills three slots of its prompt template by
sampling from fixed distributions (PROMPT_FORMAT_ARGS):
  task_instruction          5 options, 0.2 each
  focus_sentence            2 options (0.2 / 0.8)
  trigger_chain_of_thought  2 options (0.5 / 0.5)
"""
from __future__ import annotations

import json

from components import prompting

_ARGS = json.loads(prompting.PROMPT_FORMAT_ARGS)
INSTRUCTIONS = [text for text, _ in _ARGS["task_instruction"]]
# Short names used in logs and plots.
ARM_NAMES = ["combine", "crazy", "very_crazy", "new_idea", "optimization"]


def arm_of(prompt: str) -> str | None:
    """Recover which official task_instruction a prompt contains (for logging)."""
    # Check longer instructions first ("crazy ... capital C" contains "crazy idea")
    for i in sorted(range(len(INSTRUCTIONS)), key=lambda i: -len(INSTRUCTIONS[i])):
        if INSTRUCTIONS[i] in prompt:
            return ARM_NAMES[i]
    return None


class OfficialPromptSampler(prompting.TemplatePromptSampler):
    """The unmodified official sampler; also reports the arm it happened to use."""

    def sample_prompt_and_arm(self, problem_description, root, previous):
        prompt = self.sample_prompt(problem_description, root, previous)
        return prompt, arm_of(prompt)

    def update(self, arm, reward):  # baseline does not learn
        pass

    def state(self):
        return None
