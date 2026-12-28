import json
from pathlib import Path
from typing import Self, cast

from base import (
    BaseDocument,
    BaseNerelDataset,
    BaseNerelExample,
    TextTag,
    TextToken,
    TextTopic,
)


def _encode_example(example: BaseNerelExample) -> dict[str, object]:
    return {
        "tokens": example["tokens"].text,
        "tags": [{"id": tag.id, "value": tag.value} for tag in example["tags"]],
        "cls_vec": example["cls_vec"],
    }


def _decode_example(example: dict[str, object]) -> BaseNerelExample:
    tags = cast(list[dict[str, object]], example["tags"])
    return BaseNerelExample(
        tokens=BaseDocument(text=cast(list[TextToken], example["tokens"])),
        tags=[TextTag(cast(int, tag["id"]), cast(str, tag["value"])) for tag in tags],
        cls_vec=cast(list[TextTopic], example["cls_vec"]),
    )


class NerelDataset(BaseNerelDataset):
    def __init__(
        self, train: list[BaseNerelExample], test: list[BaseNerelExample]
    ) -> None:
        self.train = train
        self.test = test

    def save(self, path: str) -> None:
        payload = {
            "train": [_encode_example(example) for example in self.train],
            "test": [_encode_example(example) for example in self.test],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> Self:
        payload = cast(
            dict[str, list[dict[str, object]]],
            json.loads(Path(path).read_text(encoding="utf-8")),
        )
        return cls(
            train=[_decode_example(example) for example in payload["train"]],
            test=[_decode_example(example) for example in payload["test"]],
        )
