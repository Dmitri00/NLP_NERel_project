import json
from pathlib import Path
from typing import Self, cast

from base import BaseTextTagFabric, TextTag


class NerelTagFabric(BaseTextTagFabric):
    def __init__(self) -> None:
        self._by_id: dict[int, TextTag] = {}
        self._by_value: dict[str, TextTag] = {}

    def fit(self, tags: list[str]) -> None:
        self._by_id = {
            index: TextTag(index, value)
            for index, value in enumerate(sorted(set(tags)))
        }
        self._by_value = {tag.value: tag for tag in self._by_id.values()}

    def by_id(self, id: int) -> TextTag:
        return self._by_id[id]

    def by_value(self, value: str) -> TextTag:
        return self._by_value[value]

    def save(self, path: str) -> None:
        payload = [{"id": tag.id, "value": tag.value} for tag in self._by_id.values()]
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> Self:
        payload = cast(
            list[dict[str, object]], json.loads(Path(path).read_text(encoding="utf-8"))
        )
        fabric = cls()
        for item in payload:
            tag = TextTag(cast(int, item["id"]), cast(str, item["value"]))
            fabric._by_id[tag.id] = tag
            fabric._by_value[tag.value] = tag
        return fabric
