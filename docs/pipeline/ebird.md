# eBird benchmark

The benchmark scores a model against eBird checklist frequencies: per place and
week, the share of complete checklists that report each species, pooled over the last
ten years. It is measured
with known effort, it is independent of how the training targets are built, and it
has real zeros (a species missing from a thousand checklists is absent or rare).

eBird data cannot be redistributed, so the repository contains no frequencies. To
build the benchmark you need your own eBird frequency data and permission to use it.
The parser reads a directory of gzipped JSON lines files, one location per line:

```json
{"lat": 50.83, "lng": 12.92,
 "resp": {"numCompleteChecklists": [12, 9, 15, "... 48 values, one per week"],
          "frequencies": [{"speciesCode": "eurrob1", "frequencies": [41.7, 33.3, "... 48 values, percent"]},
                          "..."]}}
```

`numCompleteChecklists` is the yearly average of complete checklists in that week, so
the frequencies of a week with 100 rest on about 1,000 checklists. A week with fewer
than about five checklists in ten years averages to 0 and can still have positive
frequencies. A region's species list also names species that were never reported there
(all 48 frequencies 0); a species not on the list would be flagged for review if
someone reported it.

```bash
python -m pipeline.ebird data/ebird_responses data/species.csv data/benchmark/bench_20k
```

Locations that return identical lists (several points in one region) are merged into
one cell at the mean of their coordinates. eBird codes are matched to BirdNET ids
through `species.csv`; codes without a match are counted and dropped.

Some species are split in eBird but kept whole in the BirdNET taxonomy, for example
Australasian Swamphen within Purple Swamphen. `data/ebird_lumps.csv` maps the codes of
these split species to the BirdNET species that covers them (`--lumps`). Their
frequencies are added up, capped at 1, because the split species rarely share a
checklist. Without the table, a Purple Swamphen in New Zealand would count as absent.

## Output

| file | columns |
|---|---|
| `PREFIX_cells.parquet` | `cell_id, lat, lng, n_points, n_total, n_w01 … n_w48` (`numCompleteChecklists` per week) |
| `PREFIX_freq.parquet` | `cell_id, birdnet_id, ebird_code, week, freq, n` |
| `PREFIX_list.parquet` | `cell_id, birdnet_id`: every species on the cell's eBird list, reported or not |

Only positive frequencies are stored. A species absent from a cell-week with
checklists is an observed zero. The list file tells a species on the regional list
but unreported from one that is not on it.

## Reference cells

The reference benchmark has 2,325 cells of about 20 km, sampled across continents
and across effort levels (from a few checklists a year in a week to thousands), so it tests
both well-observed places, where rare species can be told apart from common ones,
and thinly observed ones, where the model has to fill gaps. These cells, and every
training cell within 150 km of them, can be held out of training
(`train_teacher.py --holdout-km 150`). See [Evaluation](../evaluation/benchmark.md)
for what is measured.
