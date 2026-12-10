"""Stage 6: eBird checklist frequencies as an independent benchmark.

    python -m pipeline.ebird RESPONSES_DIR data/species.csv data/benchmark/bench_20k

eBird publishes, per region, the share of complete checklists that report each
species in each week ("bar charts"), pooled over the last ten years. That is an
encounter rate measured with known effort, independent of how the training targets
are built, and it includes true zeros: a species missing from many checklists is
absent or rare. The geomodel is scored against it (``evaluation.benchmark``).

``numCompleteChecklists`` is the yearly average of complete checklists in that week,
so the frequencies of a week with 100 rest on about 1,000 checklists. A week with
fewer than about five checklists in ten years averages to 0 and can still have
positive frequencies. The species list of a region also names species that were
never reported there (all 48 frequencies 0); a species not on the list at all would
be flagged for review if someone reported it.

eBird data cannot be redistributed, so the repository ships no frequencies. To
build the benchmark you need your own access to the frequency data and permission
to use it. The input is gzipped JSON lines (``RESPONSES_DIR/*.jsonl.gz``), one
location per line::

    {"lat": 50.83, "lng": 12.92,
     "resp": {"numCompleteChecklists": [48 integers, yearly average of complete checklists per week],
              "frequencies": [{"speciesCode": "eurrob1", "frequencies": [48 numbers, percent]},
                              ...]}}

Weeks follow eBird's four weeks per month, the same convention as the model.
Locations that fall into the same eBird region return identical lists; they are
merged into one cell placed at the mean of their coordinates.

Outputs (parquet):

    PREFIX_cells.parquet  cell_id, lat, lng, n_points, n_total, n_w01 ... n_w48 (numCompleteChecklists)
    PREFIX_freq.parquet   cell_id, birdnet_id, ebird_code, week, freq (0-1), n (numCompleteChecklists that week)
    PREFIX_list.parquet   cell_id, birdnet_id: every species on the cell's eBird list, reported or not

Only positive frequencies are stored; a species absent from a cell-week with
checklists is an observed zero. The list file tells a species on the regional list
but unreported from one that is not on it. eBird codes are matched to BirdNET ids through the
stage-2 species table; codes without a match are counted and dropped.

Where eBird splits a species that the BirdNET taxonomy keeps whole, the split
species' codes count for the BirdNET species (``data/ebird_lumps.csv``: ebird_code,
birdnet_id). Without this, Australasian Swamphen lists would be zeros for Purple
Swamphen. Codes that meet in one BirdNET species add up (capped at 1): the split
species rarely share a checklist.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json

import numpy as np

N_WEEKS = 48


def read_responses(directory: str, keep_empty: bool = False) -> dict[str, dict]:
    """Distinct non-empty responses keyed by a hash of their content, with the points that returned them."""
    cells: dict[str, dict] = {}
    for path in sorted(glob.glob(f'{directory}/*.jsonl.gz')):
        try:
            with gzip.open(path, 'rt') as f:
                for line in f:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a write still in progress
                        continue
                    response = record['resp']
                    checklists = response['numCompleteChecklists']
                    if not keep_empty and not any(checklists):
                        continue
                    lists = sorted((s['speciesCode'], tuple(s['frequencies'])) for s in response['frequencies'])
                    key = hashlib.blake2b(json.dumps([checklists, lists]).encode(), digest_size=8).hexdigest()
                    if key not in cells:  # kept compact: codes and a float32 [species, 48] array
                        cells[key] = dict(checklists=checklists, codes=[c for c, _ in lists],
                                          values=np.array([v for _, v in lists], np.float32).reshape(len(lists), N_WEEKS),
                                          points=[])
                    cells[key]['points'].append((record['lat'], record['lng']))
        except EOFError:  # gzip file still being written
            pass
    return cells


def read_lumps(path: str | None) -> dict[str, str]:
    """eBird code -> BirdNET id for species eBird splits and the BirdNET taxonomy keeps whole."""
    if not path:
        return {}
    import csv
    with open(path, newline='', encoding='utf-8') as f:
        return {r['ebird_code']: r['birdnet_id'] for r in csv.DictReader(f)}


def parse(directory: str, species_csv: str, prefix: str, lumps: str | None = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline.taxonomy import read_species

    by_code = {r['ebird_code']: r['birdnet_id'] for r in read_species(species_csv) if r['ebird_code']}
    for code, birdnet_id in read_lumps(lumps).items():
        by_code.setdefault(code, birdnet_id)
    cells = read_responses(directory)
    c_cols: dict[str, list] = collections.defaultdict(list)
    unmatched: collections.Counter = collections.Counter()
    schema = pa.schema([('cell_id', pa.string()), ('birdnet_id', pa.string()), ('ebird_code', pa.string()),
                        ('week', pa.int8()), ('freq', pa.float32()), ('n', pa.int32())])
    listed: dict[str, list] = collections.defaultdict(list)
    batch: dict[str, list] = collections.defaultdict(list)
    n_rows = 0

    # frequency rows are written in batches, so memory stays small on the fine levels
    with pq.ParquetWriter(f'{prefix}_freq.parquet', schema, compression='zstd') as writer:
        def flush():
            if batch['week']:
                writer.write_table(pa.table({k: np.concatenate(v) for k, v in batch.items()}, schema=schema))
                batch.clear()

        for cell_id, cell in cells.items():
            points, checklists = cell['points'], cell['checklists']
            c_cols['cell_id'].append(cell_id)
            c_cols['lat'].append(sum(p[0] for p in points) / len(points))
            c_cols['lng'].append(sum(p[1] for p in points) / len(points))
            c_cols['n_points'].append(len(points))
            c_cols['n_total'].append(sum(checklists))
            for week in range(N_WEEKS):
                c_cols[f'n_w{week + 1:02d}'].append(checklists[week])
            known = np.array([code in by_code for code in cell['codes']], bool)
            unmatched.update(code for code, k in zip(cell['codes'], known) if not k)
            if not known.any():
                continue
            codes = np.array(cell['codes'], object)[known]
            values = cell['values'][known]  # [species, 48], percent
            ids = np.array([by_code[c] for c in codes], object)
            if len(set(ids)) < len(ids):  # split species of one BirdNET species: add up, first code kept
                uniq, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
                summed = np.zeros((len(uniq), N_WEEKS), np.float32)
                np.add.at(summed, inverse, values)
                ids, codes, values = uniq, codes[first], np.minimum(summed, 100)
            listed['cell_id'].append(np.full(len(ids), cell_id, object))
            listed['birdnet_id'].append(ids)
            species, week = np.nonzero(values > 0)
            batch['cell_id'].append(np.full(len(week), cell_id, object))
            batch['birdnet_id'].append(ids[species])
            batch['ebird_code'].append(codes[species])
            batch['week'].append((week + 1).astype(np.int8))
            batch['freq'].append(values[species, week] / 100)
            batch['n'].append(np.asarray(checklists, np.int32)[week])
            n_rows += len(week)
            if sum(len(w) for w in batch['week']) >= 2_000_000:
                flush()
        flush()

    pq.write_table(pa.table(dict(c_cols)), f'{prefix}_cells.parquet', compression='zstd')
    pq.write_table(pa.table({k: pa.array(np.concatenate(v) if v else np.array([], object), pa.string())
                             for k, v in (('cell_id', listed['cell_id']), ('birdnet_id', listed['birdnet_id']))}),
                   f'{prefix}_list.parquet', compression='zstd')
    print(f'{len(cells)} cells, {n_rows} frequency rows; '
          f'{len(unmatched)} eBird codes without a BirdNET id (most common: {unmatched.most_common(5)})')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('responses', help='directory with *.jsonl.gz frequency responses')
    parser.add_argument('species_csv', help='stage-2 species table (eBird codes -> BirdNET ids)')
    parser.add_argument('prefix', help='output prefix; writes PREFIX_cells.parquet, PREFIX_freq.parquet and PREFIX_list.parquet')
    parser.add_argument('--lumps', default='data/ebird_lumps.csv',
                        help="eBird codes of split species -> the BirdNET species that covers them ('' for none)")
    args = parser.parse_args(argv)
    parse(args.responses, args.species_csv, args.prefix, args.lumps)


if __name__ == '__main__':
    main()
