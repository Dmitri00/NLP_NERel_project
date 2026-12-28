from pathlib import Path

from base import (
    BaseDatasetStorage,
    BaseNerelDataset,
    BaseNerelDatasetBundle,
    BaseTextTagFabric,
)

from .nerel_dataset_bundle import NerelDatasetBundle


class DatasetStorage(BaseDatasetStorage):
    def __init__(
        self,
        dataset_type: type[BaseNerelDataset],
        fabric_type: type[BaseTextTagFabric],
    ) -> None:
        self._dataset_type = dataset_type
        self._fabric_type = fabric_type

    def save(self, path: str, dataset: BaseNerelDatasetBundle) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        dataset.dataset().save(str(target / "dataset.json"))
        dataset.tag_fabric.save(str(target / "tags.json"))

    def load(self, path: str) -> BaseNerelDatasetBundle:
        source = Path(path)
        return NerelDatasetBundle(
            self._dataset_type.load(str(source / "dataset.json")),
            self._fabric_type.load(str(source / "tags.json")),
        )
