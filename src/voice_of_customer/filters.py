"""Filtros por metadados, aplicados do mesmo jeito nas duas buscas e nas contagens."""

from dataclasses import dataclass
from datetime import date

import pandas as pd


def day_number(day) -> int:
    """Data como inteiro AAAAMMDD, formato que o índice vetorial consegue comparar."""
    return day.year * 10000 + day.month * 100 + day.day


@dataclass(frozen=True)
class Filters:
    scores: tuple[int, ...] = ()
    delivery_status: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    states: tuple[str, ...] = ()
    purchased_from: date | None = None
    purchased_to: date | None = None

    def _lists(self) -> dict[str, tuple]:
        fields = {
            "score": self.scores,
            "delivery_status": self.delivery_status,
            "category": self.categories,
            "state": self.states,
        }
        return {field: values for field, values in fields.items() if values}

    def mask(self, table: pd.DataFrame) -> pd.Series:
        selection = pd.Series(True, index=table.index)
        for field, values in self._lists().items():
            selection &= table[field].isin(values)
        if self.purchased_from:
            selection &= table["purchase_date"] >= pd.Timestamp(self.purchased_from)
        if self.purchased_to:
            selection &= table["purchase_date"] <= pd.Timestamp(self.purchased_to)
        return selection

    def to_chroma(self) -> dict | None:
        conditions = [{field: {"$in": list(v)}} for field, v in self._lists().items()]
        if self.purchased_from:
            conditions.append({"purchase_date": {"$gte": day_number(self.purchased_from)}})
        if self.purchased_to:
            conditions.append({"purchase_date": {"$lte": day_number(self.purchased_to)}})
        if len(conditions) > 1:
            return {"$and": conditions}
        return conditions[0] if conditions else None


NO_FILTERS = Filters()
