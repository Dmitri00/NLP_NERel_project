import json
from pathlib import Path
from typing import cast

from base import BaseDocument, BaseModel, BaseTextPrediction, TextTag, TextTopic


class ConstantModel(BaseModel):
    def __init__(self, tag: TextTag, topics: list[TextTopic]) -> None:
        self._tag = tag
        self._topics = topics.copy()

    def infer(self, documents: list[BaseDocument]) -> list[BaseTextPrediction]:
        return [
            BaseTextPrediction(
                input_text=BaseDocument(text=document.text.copy()),
                tag_prediction=[self._tag for _ in document.text],
                topic_prediction=self._topics.copy(),
            )
            for document in documents
        ]

    def save(self, path: str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "tag": {"id": self._tag.id, "value": self._tag.value},
                    "topics": self._topics,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self, path: str) -> None:
        payload = cast(
            dict[str, object], json.loads(Path(path).read_text(encoding="utf-8"))
        )
        tag = cast(dict[str, object], payload["tag"])
        self._tag = TextTag(cast(int, tag["id"]), cast(str, tag["value"]))
        self._topics = cast(list[TextTopic], payload["topics"])
