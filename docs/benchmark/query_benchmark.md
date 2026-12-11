| Query | Rows scanned | Rows matched | Median ms | Max ms | < 500 ms |
|---|---|---|---|---|---|
| Direct: mean/max/min tmax + sum/count rain by division | 123,840 | 122,880 | 14.69 | 20.35 | yes |
| Direct: sum rain by district (64 groups) | 123,840 | 122,880 | 14.97 | 19.81 | yes |
| Filtered: 2 divisions, last 2 years, tmax >= 25, group by district | 123,840 | 10,083 | 3.41 | 3.96 | yes |
| Filtered: one district, one month, no grouping | 123,840 | 30 | 1.69 | 1.85 | yes |
| Filtered yields: Boro, latest year, group by division | 2,496 | 320 | 1.02 | 1.12 | yes |

| Storage | Parquet | CSV |
|---|---|---|
| File size (MB) | 0.92 | 10.26 |
| Load time (ms) | 15.29 | 130.09 |
| In memory (MB) | Arrow 13.64 | pandas 18.12 |
