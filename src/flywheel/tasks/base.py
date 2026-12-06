from abc import ABC, abstractmethod


class Task(ABC):
    """What a task type must answer for the stages.

    A row is a JSON object in a dataset version. Its input is what the model
    sees; its label is what the model should produce. `key` identifies the
    input alone, so the same prompt with a different answer is still the same
    row for deduplication and for keeping eval rows out of training.
    """

    name: str

    @abstractmethod
    def normalize(self, raw: dict) -> dict | None:
        """A source record as a row, or None if it is not usable."""

    @abstractmethod
    def from_traffic(self, record: dict) -> dict | None:
        """A served request/response log record as an (unlabeled) row."""

    @abstractmethod
    def key(self, row: dict) -> str: ...

    @abstractmethod
    def is_labeled(self, row: dict) -> bool: ...

    @abstractmethod
    def input_text(self, row: dict) -> str:
        """The input as plain text, for rules and spot checks."""

    @abstractmethod
    def label(self, row: dict) -> str | None: ...

    @abstractmethod
    def with_label(self, row: dict, label: str, labeler: str) -> dict: ...

    @abstractmethod
    def teacher_messages(self, row: dict) -> list[dict]:
        """Chat messages a teacher model answers to label this row."""

    @abstractmethod
    def model_request(self, row: dict) -> dict:
        """Body fields (besides model and max_tokens) for /v1/chat/completions."""

    @abstractmethod
    def training_example(self, row: dict) -> dict:
        """One line of the backend's training JSONL."""

    @abstractmethod
    def score(self, prediction: str, reference: str, metric: str) -> float:
        """A score in [0, 1] for one eval row (not for metric judge)."""
