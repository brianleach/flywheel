"""Task types. Stages only call the `Task` interface, so a new task type
(encoder-classifier, embedding) is a new module registered here."""

from flywheel.tasks.base import Task
from flywheel.tasks.lora_llm import LoraLLM

TASKS: dict[str, type[Task]] = {"lora-llm": LoraLLM}


def get_task(name: str) -> Task:
    if name == "rl-env":
        raise NotImplementedError(
            "the stages cannot run task rl-env yet; `flywheel rl-check` is what is built "
            "(docs/rl-plan.md)"
        )
    try:
        return TASKS[name]()
    except KeyError:
        raise ValueError(f"unknown task {name!r}; known: {sorted(TASKS)}") from None
