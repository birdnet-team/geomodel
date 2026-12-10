"""Evidence for reported names that cover several model species.

    python -m pipeline.name_evidence MAP_DIR SPECIES_CSV RECORDS OUT_CSV [--splits data/name_splits.csv] [--threads 4] [--mem 4GB]

Some datasets report a split species under the name it had before the split, without
a subspecies: eBird's checklists on GBIF report the American Yellow Warbler as
"Setophaga petechia", which in the model's taxonomy is the Mangrove Warbler. Nothing
in such a record says which of the two it is. Where each species lives does: stage 3
(``pipeline.gbif_targets --name-evidence``) lets records that are labelled in the
model's taxonomy vote per region on what the reported name means there.

This script writes those votes. ``RECORDS`` is a parquet table of labelled records
with coordinates, one row per record: ``birdnet_id``, ``lat``, ``lon``, optionally ``source`` (for example
sound recordings from archives that follow a current taxonomy). The reported names
and the species each can mean come from two places:

- the stage-1 output: a reported name with a subspecies epithet that is a model
  species ("Corvus corone cornix" -> *Corvus cornix*) links "Corvus corone" to the
  Hooded Crow, if GBIF matched the trinomial as a name of its own (a subspecies, or a
  synonym of the species it became); "Vireo olivaceus griseus", which GBIF matched to
  the Red-eyed Vireo, links nothing;
- ``--splits``, a table ``reported_name, scientific_name`` for splits that no
  subspecies record in the download shows.

``OUT_CSV`` has one row per reported name, H3 resolution-2 region and species:
``name, region, birdnet_id, n`` with ``n`` records of that species in the region.
Both the split species and the species that kept the name get rows, so each region
goes to the one recorded there most. A record of the species that kept the name
counts only if its source (column ``source`` of ``RECORDS``, if present) has at
least 5 records of the split species: a source that does not label the split
species uses the name for both. Where several species were split from a name, it
counts in a region only if the source labels each split species recorded in that
region: Xeno-canto labels the Bornean Forktail but files the Northern Forktail of
China under "Enicurus leschenaulti", which is the Javan Forktail.
"""
from __future__ import annotations

import argparse
import pathlib

from pipeline.gbif_targets import known_trinomial_sql

MIN_SPLIT = 5


def build(map_dir: str, species_csv: str, records: str, out_csv: str, splits: str | None = None,
          threads: int = 4, mem: str = '4GB') -> None:
    import duckdb
    import h3
    import pandas as pd

    con = duckdb.connect(config={'threads': threads, 'memory_limit': mem})
    files = sorted(str(p) for p in pathlib.Path(map_dir).glob('part_*.parquet'))
    species = con.execute(f"SELECT * FROM read_csv_auto('{species_csv}', all_varchar=true)").df()
    if 'gbif_key' not in species:
        species['gbif_key'] = None
    species = species[['birdnet_id', 'scientific_name', 'gbif_key']]
    ids = dict(zip(species.scientific_name, species.birdnet_id))
    con.register('species', species)
    map_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{files[0]}')").fetchall()]
    known = 'AND ' + known_trinomial_sql('try_cast(s.gbif_key AS INTEGER)') if 'taxon_key' in map_cols else ''
    links = con.execute(f"""SELECT DISTINCT m.name, s.birdnet_id
        FROM read_parquet({files!r}) m JOIN species s ON s.scientific_name = split_part(m.name, ' ', 1) || ' ' || m.subsp
        WHERE m.subsp IS NOT NULL AND m.name <> s.scientific_name {known}""").df()
    if splits:
        extra = pd.read_csv(splits)
        missing = sorted(set(extra.scientific_name) - set(ids))
        if missing:
            raise SystemExit(f'not in {species_csv}: {missing}')
        links = pd.concat([links, pd.DataFrame(dict(name=extra.reported_name, birdnet_id=extra.scientific_name.map(ids)))])
    links = links.drop_duplicates()
    own = links.assign(own=links.name.map(ids)).dropna().rename(columns={'birdnet_id': 'split'})
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{records}')").fetchall()]
    source = 'source' if 'source' in cols else "'all'"
    rec = con.execute(f"""SELECT birdnet_id, lat, lon, {source} AS source FROM read_parquet('{records}')
        WHERE birdnet_id IS NOT NULL AND lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180
          AND NOT (lat = 0 AND lon = 0)""").df()
    rec = rec[rec.birdnet_id.isin(set(links.birdnet_id) | set(own.own))]
    rec['region'] = [h3.latlng_to_cell(a, b, 2) for a, b in zip(rec.lat.values, rec.lon.values)]
    counts = rec.groupby(['source', 'birdnet_id', 'region']).size().rename('n').reset_index()
    # A label with the name's own species is a vote only from a source that also labels the
    # split species (MIN_SPLIT records): elsewhere it may stand for both, like the reported name.
    labelled = counts.groupby(['source', 'birdnet_id']).n.sum().rename('total').reset_index()
    splits_it = own.merge(labelled[labelled.total >= MIN_SPLIT], left_on='split', right_on='birdnet_id')[['name', 'own', 'source']]
    own_votes = splits_it.drop_duplicates().merge(counts, left_on=['own', 'source'], right_on=['birdnet_id', 'source'])
    # In a region, such a label counts only if the source also labels each split species recorded there:
    # an archive that splits off one species of a name but not another uses the name for the other one too.
    present = own.merge(counts, left_on='split', right_on='birdnet_id')[['name', 'region', 'split']].drop_duplicates()
    labels = labelled[labelled.total >= MIN_SPLIT][['source', 'birdnet_id']].rename(columns={'birdnet_id': 'split'})
    need = present.merge(own_votes[['name', 'region', 'source']].drop_duplicates(), on=['name', 'region'])
    need = need.merge(labels.assign(has=True), on=['source', 'split'], how='left')
    blind = need[need.has.isna()][['name', 'region', 'source']].drop_duplicates().assign(blind=True)
    own_votes = own_votes.merge(blind, on=['name', 'region', 'source'], how='left')
    own_votes = own_votes[own_votes.blind.isna()].drop(columns='blind')
    split_votes = links.merge(counts, on='birdnet_id')
    out = (pd.concat([split_votes, own_votes])[['name', 'region', 'birdnet_id', 'n']]
           .groupby(['name', 'region', 'birdnet_id']).n.sum().reset_index().sort_values(['name', 'region', 'birdnet_id']))
    out.to_csv(out_csv, index=False)
    print(f'{len(out)} rows: {out.name.nunique()} reported names, {out.birdnet_id.nunique()} species, '
          f'{len(links)} name-species links -> {out_csv}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('map_dir', help='stage-1 output directory')
    parser.add_argument('species_csv', help='stage-2 species table')
    parser.add_argument('records', help='parquet table of labelled records: birdnet_id, lat, lon')
    parser.add_argument('out', help='output CSV for gbif_targets --name-evidence')
    parser.add_argument('--splits', help='CSV (reported_name, scientific_name) of splits without subspecies records')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--mem', default='4GB', help='DuckDB memory limit')
    args = parser.parse_args()
    build(args.map_dir, args.species_csv, args.records, args.out, args.splits, args.threads, args.mem)


if __name__ == '__main__':
    main()
