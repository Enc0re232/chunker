from __future__ import annotations

import inspect

import pandas as pd
import pytest

from pandas_series_chunker import split_dataframe


@pytest.fixture
def example_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dt": pd.to_datetime(
                [
                    "2023-01-01 00:00:01",
                    "2023-01-01 00:00:01",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:03",
                ]
            )
        }
    )


@pytest.mark.parametrize(
    ("chunk_size", "expected_sizes"),
    [
        (1, [2, 3, 1]),
        (2, [2, 3, 1]),
        (3, [5, 1]),
        (4, [5, 1]),
        (5, [5, 1]),
        (6, [6]),
        (10, [6]),
    ],
)
def test_assignment_examples(
    example_df: pd.DataFrame,
    chunk_size: int,
    expected_sizes: list[int],
) -> None:
    chunks = list(split_dataframe(example_df, by="dt", chunk_size=chunk_size))

    assert [len(chunk) for chunk in chunks] == expected_sizes


def test_same_date_never_appears_in_different_chunks(example_df: pd.DataFrame) -> None:
    chunks = list(split_dataframe(example_df, by="dt", chunk_size=2))

    seen: set[pd.Timestamp] = set()
    for chunk in chunks:
        current_values = set(chunk["dt"])
        assert seen.isdisjoint(current_values)
        seen.update(current_values)


def test_all_rows_and_order_are_preserved(example_df: pd.DataFrame) -> None:
    chunks = list(split_dataframe(example_df, by="dt", chunk_size=3))
    result = pd.concat(chunks)

    pd.testing.assert_frame_equal(result, example_df)


def test_group_larger_than_chunk_size_is_not_split() -> None:
    df = pd.DataFrame(
        {
            "dt": pd.to_datetime(
                ["2023-01-01"] * 10 + ["2023-01-02"] * 2
            )
        }
    )

    chunks = list(split_dataframe(df, by="dt", chunk_size=3))

    assert [len(chunk) for chunk in chunks] == [10, 2]


def test_original_task_dataframe() -> None:
    dates = pd.date_range(
        "2023-01-01 00:00:00",
        "2023-01-01 00:00:05",
        freq="s",
    )
    df = pd.DataFrame({"dt": dates.repeat(3)})

    chunks = list(split_dataframe(df, by="dt", chunk_size=4))

    assert [len(chunk) for chunk in chunks] == [6, 6, 6]


def test_unsorted_key_is_rejected() -> None:
    df = pd.DataFrame(
        {
            "dt": pd.to_datetime(
                [
                    "2023-01-01 00:00:01",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:01",
                ]
            )
        }
    )

    with pytest.raises(ValueError):
        list(split_dataframe(df, by="dt", chunk_size=2))


def test_empty_dataframe_returns_no_chunks() -> None:
    df = pd.DataFrame({"dt": pd.Series([], dtype="datetime64[ns]")})

    assert list(split_dataframe(df, by="dt", chunk_size=3)) == []


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_non_positive_chunk_size_is_rejected(chunk_size: int) -> None:
    df = pd.DataFrame({"dt": pd.to_datetime(["2023-01-01"])})

    with pytest.raises(ValueError):
        list(split_dataframe(df, by="dt", chunk_size=chunk_size))


def test_missing_column_is_rejected(example_df: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        list(split_dataframe(example_df, by="missing", chunk_size=2))


def test_missing_key_values_are_rejected() -> None:
    df = pd.DataFrame(
        {"dt": pd.to_datetime(["2023-01-01", None, "2023-01-02"])}
    )

    with pytest.raises(ValueError):
        list(split_dataframe(df, by="dt", chunk_size=2))


def test_function_is_lazy_generator(example_df: pd.DataFrame) -> None:
    result = split_dataframe(example_df, by="dt", chunk_size=2)

    assert inspect.isgenerator(result)
