from collections.abc import Iterator

import pandas as pd


def split_dataframe(
    df: pd.DataFrame,
    *,
    by: str,
    chunk_size: int,
) -> Iterator[pd.DataFrame]:
    """Разбивает DataFrame на чанки, не разделяя одинаковые значения by."""

    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть больше 0")

    if by not in df.columns:
        raise KeyError(f"Столбец {by!r} не найден")

    if df.empty:
        return

    key = df[by]

    if key.hasnans:
        raise ValueError(f"Столбец {by!r} содержит пропуски")

    if not key.is_monotonic_increasing:
        raise ValueError(f"Столбец {by!r} должен быть отсортирован")

    values = key.array
    start = 0

    for stop in range(1, len(df)):
        chunk_len = stop - start

        # Одинаковое значение нельзя разделять между чанками
        if chunk_len >= chunk_size and values[stop] != values[stop - 1]:
            yield df.iloc[start:stop]
            start = stop

    # Последний чанк может быть меньше заданного размера
    if start < len(df):
        yield df.iloc[start:]