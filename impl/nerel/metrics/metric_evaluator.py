from base import BaseMetric, BaseMetricEvaluator, BaseNerelExample, BaseTextPrediction


class MetricEvaluator(BaseMetricEvaluator):
    def __init__(self) -> None:
        self._metrics: list[BaseMetric] = []

    def add(self, metric: BaseMetric) -> None:
        self._metrics.append(metric)

    def eval(
        self, y_true: list[BaseNerelExample], y_pred: list[BaseTextPrediction]
    ) -> dict[str, float]:
        return {
            metric.get_name(): metric.eval(y_true, y_pred) for metric in self._metrics
        }
