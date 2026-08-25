import pandas as pd

from pandas_series_chunker import split_dataframe


df = pd.DataFrame({
    "dt": pd.to_datetime([
        "2023-01-01 00:00:01",
        "2023-01-01 00:00:01",
        "2023-01-01 00:00:02",
        "2023-01-01 00:00:02",
        "2023-01-01 00:00:02",
        "2023-01-01 00:00:03",
    ])
})

for chunk_size in [1, 2, 3, 4, 5, 6, 10]:
    print(f"\nchunk_size = {chunk_size}")

    chunks = split_dataframe(
        df,
        by="dt",
        chunk_size=chunk_size,
    )

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nЧанк {i}, размер = {len(chunk)}")
        print(chunk)