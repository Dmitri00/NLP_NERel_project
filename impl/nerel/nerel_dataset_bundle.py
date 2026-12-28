from base import BaseNerelDataset, BaseNerelDatasetBundle, BaseTextTagFabric


class NerelDatasetBundle(BaseNerelDatasetBundle):
    def __init__(
        self, records: BaseNerelDataset, tag_fabric: BaseTextTagFabric
    ) -> None:
        self._dataset = records
        self.tag_fabric = tag_fabric

    def dataset(self) -> BaseNerelDataset:
        return self._dataset
