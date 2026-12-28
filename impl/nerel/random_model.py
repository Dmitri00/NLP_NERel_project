import json
from pathlib import Path
from random import Random
from typing import cast

from base import BaseDocument, BaseModel, BaseTextPrediction, TextTag


class RandomModel(BaseModel):
    def __init__(self, tags: list[TextTag], topic_count: int, seed: int = 42) -> None:
        self._tags = tags.copy()
        self._topic_count = topic_count
        self._random = Random(seed)

    def infer(self, documents: list[BaseDocument]) -> list[BaseTextPrediction]:
        return [
            BaseTextPrediction(
                input_text=BaseDocument(text=document.text.copy()),
                tag_prediction=[self._random.choice(self._tags) for _ in document.text],
                topic_prediction=[
                    self._random.choice((0, 1)) for _ in range(self._topic_count)
                ],
            )
            for document in documents
        ]

    def save(self, path: str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "tags": [{"id": tag.id, "value": tag.value} for tag in self._tags],
                    "topic_count": self._topic_count,
                    "random_state": self._random.getstate(),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self, path: str) -> None:
        payload = cast(
            dict[str, object], json.loads(Path(path).read_text(encoding="utf-8"))
        )
        self._tags = [
            TextTag(cast(int, tag["id"]), cast(str, tag["value"]))
            for tag in cast(list[dict[str, object]], payload["tags"])
        ]
        self._topic_count = cast(int, payload["topic_count"])
        version, state, gauss = cast(
            tuple[int, list[int], float | None], payload["random_state"]
        )
        self._random.setstate((version, tuple(state), gauss))
