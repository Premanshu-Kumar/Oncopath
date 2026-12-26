"""Recent predictions, so reports can only describe results the server produced."""

from collections import OrderedDict
from typing import Optional

MAX_ENTRIES = 500
_predictions: "OrderedDict[str, dict]" = OrderedDict()


def save(prediction_id: str, result: dict) -> None:
    _predictions[prediction_id] = result
    while len(_predictions) > MAX_ENTRIES:
        _predictions.popitem(last=False)


def get(prediction_id: str) -> Optional[dict]:
    return _predictions.get(prediction_id)
