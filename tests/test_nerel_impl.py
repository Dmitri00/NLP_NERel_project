from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from base import BaseDocument, BaseNerelExample, TextTag
from impl.nerel.dataset.dataset_storage import DatasetStorage
from impl.nerel.dataset.nerel_dataset import NerelDataset
from impl.nerel.dataset.nerel_dataset_bundle import NerelDatasetBundle
from impl.nerel.dataset.nerel_tag_fabric import NerelTagFabric
from impl.nerel.metrics.macro_metric import MacroMetric
from impl.nerel.metrics.metric_evaluator import MetricEvaluator
from impl.nerel.models.constant_model import ConstantModel
from impl.nerel.models.random_model import RandomModel


class NerelImplementationTest(TestCase):
    def test_dataset_and_tags_round_trip(self) -> None:
        fabric = NerelTagFabric()
        fabric.fit(["O", "B-PERSON", "O"])
        example = BaseNerelExample(
            tokens=BaseDocument(text=["Анна"]),
            tags=[fabric.by_value("B-PERSON")],
            cls_vec=[1, 0],
        )
        storage = DatasetStorage(NerelDataset, NerelTagFabric)
        bundle = NerelDatasetBundle(NerelDataset([example], []), fabric)

        with TemporaryDirectory() as directory:
            storage.save(directory, bundle)
            restored = storage.load(directory)

        self.assertEqual(restored.dataset().train, [example])
        self.assertEqual(restored.dataset().test, [])
        self.assertEqual(restored.tag_fabric.by_id(0), TextTag(0, "B-PERSON"))

    def test_constant_model_round_trip(self) -> None:
        document = BaseDocument(text=["Анна", "пришла"])
        tag = TextTag(0, "O")
        model = ConstantModel(tag, [1, 0])
        restored = ConstantModel(TextTag(1, "B-PERSON"), [])

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.json")
            model.save(path)
            restored.load(path)

        prediction = restored.infer([document])[0]
        self.assertEqual(prediction["input_text"], document)
        self.assertEqual(prediction["tag_prediction"], [tag, tag])
        self.assertEqual(prediction["topic_prediction"], [1, 0])

    def test_random_model_restores_generator_state(self) -> None:
        documents = [BaseDocument(text=["Анна", "пришла"])]
        model = RandomModel([TextTag(0, "O"), TextTag(1, "B-PERSON")], 30)
        model.infer(documents)
        restored = RandomModel([], 0)

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "model.json")
            model.save(path)
            restored.load(path)

        self.assertEqual(restored.infer(documents), model.infer(documents))

    def test_token_metrics_exclude_only_matching_outside_tags(self) -> None:
        outside = TextTag(0, "O")
        person = TextTag(1, "B-PERSON")
        document = BaseDocument(text=["Она", "зовёт", "Анну"])
        examples = [
            BaseNerelExample(
                tokens=document, tags=[outside, outside, person], cls_vec=[]
            )
        ]
        predictions = ConstantModel(outside, []).infer([document])
        predictions[0]["tag_prediction"] = [outside, person, outside]

        def score(
            actual: list[int],
            predicted: list[int],
            *,
            labels: list[int],
            average: str,
            zero_division: int,
        ) -> float:
            self.assertEqual(actual, [0, 1])
            self.assertEqual(predicted, [1, 0])
            self.assertEqual(labels, [1])
            self.assertEqual(average, "macro")
            self.assertEqual(zero_division, 0)
            return 0.25

        evaluator = MetricEvaluator()
        evaluator.add(MacroMetric("f1", score, [1], "tokens"))
        self.assertEqual(evaluator.eval(examples, predictions), {"f1-tokens": 0.25})
