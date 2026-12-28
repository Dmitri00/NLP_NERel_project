from collections.abc import Callable
from typing import Literal

from base import BaseMetric, BaseNerelExample, BaseTextPrediction


def metric_targets(
    y_true: list[BaseNerelExample],
    y_pred: list[BaseTextPrediction],
    target: Literal["tokens", "topics"],
) -> tuple[list[int] | list[list[int]], list[int] | list[list[int]]]:
    if target == "tokens":
        # Одна маска для обеих сторон сохраняет соответствие исходным словам.
        pairs = [
            (actual.id, predicted.id)
            for example, prediction in zip(y_true, y_pred)
            for actual, predicted in zip(example["tags"], prediction["tag_prediction"])
            if actual.value != "O" or predicted.value != "O"
        ]
        return (
            [actual for actual, _ in pairs],
            [predicted for _, predicted in pairs],
        )
    return (
        [example["cls_vec"] for example in y_true],
        [prediction["topic_prediction"] for prediction in y_pred],
    )


class MacroMetric(BaseMetric):
    def __init__(
        self,
        name: str,
        scorer: Callable[..., float],
        label_ids: list[int],
        target: Literal["tokens", "topics"],
    ) -> None:
        self._name = name
        self._scorer = scorer
        self._label_ids = label_ids.copy()
        self._target: Literal["tokens", "topics"] = target

    def eval(
        self, y_true: list[BaseNerelExample], y_pred: list[BaseTextPrediction]
    ) -> float:
        actual, predicted = metric_targets(y_true, y_pred, self._target)
        if self._target == "tokens" and not actual:
            return 0.0
        return float(
            self._scorer(
                actual,
                predicted,
                labels=self._label_ids,
                average="macro",
                zero_division=0,
            )
        )

    def get_name(self) -> str:
        return f"{self._name}-{self._target}"
