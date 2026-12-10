"""Stage 3: count observer-days per species and per taxon group from the stage-1 records.

    python -m pipeline.gbif_targets data/gbif_map data/species.csv data/targets \\
        [--effort naturalist|modeled|group] [--bird-source tiered|prefer-ebird|ebird|all]
        [--half-life 10] [--ref-year 2026] [--min-year 0] [--max-year 0] [--threads 8] [--mem 24GB] [--chunks 1]

The unit of evidence is the **observer-day**: one observer, one date, one H3 cell at
resolution 5 (~250 km²). However many records an observer makes of a species that
day, they count once. Records without an observer count as one observer-day per
dataset, date and cell. An observer with records in 20 or more cells on one date is a
bulk upload under one name (a garden bird count, for example), not a person; those
records are left out, since merging them would make one list of many gardens.

For a species in a cell and week:

    k   = observer-days on which the species was recorded
    n   = observer-days on which anything of its taxon group was recorded
    k/n = encounter rate, the training target

The effort ``n`` differs by group. For birds it counts every bird record, because
most bird data come from complete checklists (eBird) on which any species could have
been reported. For the other groups it counts observer-days with any *modeled*
species of the group (target-group background), since those records are incidental.

With ``--effort naturalist`` (the default) the non-bird species share one effort instead: the
observer-days with any record of any taxon outside eBird's bird-only checklists.
Their rates are then shares of all naturalist activity in the place, which puts a
crab, a frog and a mammal on one scale and gives a species real zeros where
naturalists are active but never record it. Small groups need this: when a group
has only a few modeled species, the group's own effort is mostly the records of
those species, and their rates are close to 1 wherever they are recorded at all.

Bird rates depend on how people report. On complete checklists (eBird) every
species seen is listed; on platforms for single observations people tend to report
notable birds (a sparrowhawk, a flock of bramblings) and leave out common ones, so
an observer-day with only a sparrowhawk makes it look common. ``--bird-source ebird``
counts birds (species and effort) from eBird's checklists only. ``prefer-ebird`` does
so in every cell and week with at least ``--min-ebird`` eBird observer-days and uses
all datasets elsewhere, so places with few eBird checklists keep their data. ``tiered``
(the default) adds a middle step: where eBird is thin, birds come from eBird and the
other list-like datasets (at least 15 bird records per observer-day, such as national
checklist portals and bird atlases) if those reach ``--min-ebird`` observer-days, and
from all datasets only where they do not. Species
that eBird's dataset never reports (it leaves out sensitive species) keep their
records from the other datasets everywhere.

``--effort modeled`` narrows that effort to observer-days on which a species of the
model (any group, birds included) was recorded, so a day spent photographing plants
or fungi does not count against a frog. With either shared effort, non-bird records
from eBird's dataset are left out of the counts as they are of the effort.

Recent years weigh more: each observer-day counts ``0.5 ** ((ref_year - year) / half_life)``
in ``k_w`` and ``n_w``. ``--min-year`` and ``--max-year`` drop records outside a year window
(held-out-year tests, ``evaluation.held_out_years``).

``SPECIES_CSV`` comes from stage 2 (``pipeline.taxonomy``): one row per model species
with ``birdnet_id``, ``scientific_name``, ``taxon_group`` and the GBIF species key ``gbif_key``.

Which model species a record belongs to. GBIF's backbone and the model's taxonomy
disagree for recent splits and genus changes: GBIF may lump two species the model
keeps apart, or file a species under its former genus, so a species key can stand
for the wrong species or none. When stage 1 kept the reported name, a record is
assigned, in this order,

1. by its reported name, if that is the scientific name or a former name (``aliases``)
   of exactly one model species. With a subspecies epithet, genus + subspecies is tried
   first ("Corvus corone cornix" is *Corvus cornix*). Without one, a binomial that has
   such a split species goes by a vote in the H3 resolution-2 region (at least 5 votes
   and a majority), else to its own species. Votes are its records with a subspecies
   that is a model species, records under the name of a species split from it, and its
   records with any other subspecies, which count for the species of their GBIF key
   ("Anser fabalis rossicus": Tundra Bean Goose) or else for its own species, and its
   records without a subspecies from datasets that report by name each split species
   with votes in the region, which count for its own species, as do these datasets'
   records under the other names of its own species. eBird's
   checklists report the American Yellow Warbler as "Setophaga petechia": where other
   datasets report "Setophaga aestiva" these are American Yellow Warblers, where they
   report Caribbean subspecies of *petechia*, Mangrove Warblers. Labelled recordings
   (``--name-evidence``) that reach the vote rule on their own decide the region; a
   region with fewer votes, all for one species, takes that species; other regions
   without enough votes follow the decided regions within two rings. Domestic forms
   (``--domestic``) get no votes in a region where the wild species has records under
   its own name or recordings: there, "Mustela putorius" is the European Polecat, even
   where many pet ferrets are reported as "Mustela putorius furo"; they take a region
   only by the vote rule. A subspecies record
   names a split species only within 3,000 km of the species' records under its own
   name or in recordings, if it has any. A name of no model species casts no votes;
2. without a reported name, by the name of its species key, with that name's region
   vote (an atlas that publishes a lumped GBIF key lumps);
3. by its species key, to the model species that the name-matched records with that
   key belong to (records under a model species' name only): in the same H3 resolution-2
   region if any there, else overall (so a lumped key is split by place: moorhens in
   Europe, gallinules in the Americas);
4. by its species key through the stage-2 table, for keys no name-matched record explains.

Outputs in ``OUT_DIR``:

    species_res5.parquet  cell, week, grp, birdnet_id, k, k_w, n_years, year_max
    effort_res5.parquet   cell, week, grp, n, n_w, n_species
"""

from __future__ import annotations

import argparse
import pathlib
import time

AVES_CLASS_KEY = 212
H3_RES = 5
EBIRD_DATASET = '4fa7b334-ce0d-4e88-aaae-2e0c138d049e'  # eBird Observation Dataset on GBIF
LIST_LIKE = 15  # bird records per observer-day from which a dataset counts as list-like (--bird-source tiered)
BULK_CELLS = 20  # an observer with records in this many resolution-5 cells on one date is not one person
SUBSP_KM = 3000  # a subspecies record names a split species only this close to its records under its own name


def known_trinomial_sql(child_key: str) -> str:
    """SQL condition: GBIF matched the record's trinomial as a name of its own.

    A real trinomial matches below species rank ("Circus cyaneus hudsonius") or as a
    synonym of the species it became ("Corvus corone cornix" -> key of *Corvus cornix*,
    the model species' key ``child_key``). A trinomial that GBIF matched only to the
    binomial's species ("Vireo olivaceus griseus") is a typing or labelling error and
    must not link the binomial to another species. ``taxon_key`` 0 (unknown) passes.
    """
    return (f'(m.taxon_key IS DISTINCT FROM m.species_key OR m.taxon_key = 0 '
            f'OR m.species_key = {child_key})')


def h3_parent_sql(res: int) -> str:
    """SQL expression for the H3 parent of ``cell6`` at a coarser resolution.

    An H3 index stores its resolution in bits 52-55 and one 3-bit digit per
    resolution below that; unused digits are 7. Setting the resolution field and
    filling the finer digits gives the parent without a lookup.
    """
    fill = sum(7 << ((15 - r) * 3) for r in range(res + 1, 16))
    return f'((cell6 & ~(15::UBIGINT << 52)) | ({res}::UBIGINT << 52) | {fill}::UBIGINT)'


def build(map_dir: str, species_csv: str, out_dir: str, *, half_life: float = 10.0, ref_year: int = 2026,
          min_year: int = 0, max_year: int = 0, effort: str = 'naturalist', bird_source: str = 'tiered',
          min_ebird: int = 5, threads: int = 8, mem: str = '24GB', temp_limit: str = '300GB',
          limit_files: int = 0, name_evidence: str | None = None, domestic: str | None = None,
          chunks: int = 1) -> None:
    import duckdb
    import h3
    import numpy as np

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in pathlib.Path(map_dir).glob('part_*.parquet'))
    if not files:
        raise SystemExit(f'no part_*.parquet in {map_dir}')
    if limit_files:
        files = files[:limit_files]
    if effort not in ('group', 'naturalist', 'modeled'):
        raise ValueError(f'unknown effort definition {effort!r}')
    if bird_source not in ('all', 'ebird', 'prefer-ebird', 'tiered'):
        raise ValueError(f'unknown bird source {bird_source!r}')
    other = "'Other'" if effort in ('naturalist', 'modeled') else 't.grp'

    con = duckdb.connect()
    con.execute(f"SET threads={threads}; SET memory_limit='{mem}'; SET temp_directory='{out}/_tmp'; "
                f"SET max_temp_directory_size='{temp_limit}'; SET preserve_insertion_order=false")
    map_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{files[0]}')").fetchall()]
    has_names, has_subsp = 'name' in map_cols, 'subsp' in map_cols

    # One GBIF key can stand for several BirdNET species when GBIF lumps a split;
    # stage 2 only keeps keys that are unique, min() just makes the choice explicit.
    con.execute(f"""CREATE TABLE tax AS
        SELECT try_cast(gbif_key AS INTEGER) AS species_key, min(birdnet_id) AS birdnet_id,
               any_value(taxon_group) AS grp
        FROM read_csv_auto('{species_csv}', all_varchar=true)
        WHERE gbif_key IS NOT NULL AND gbif_key <> '' GROUP BY 1""")
    con.execute(f"""CREATE TABLE grp_of AS SELECT birdnet_id, any_value(taxon_group) AS grp
        FROM read_csv_auto('{species_csv}', all_varchar=true) GROUP BY 1""")

    years = [f'year >= {min_year}' if min_year else '', f'year <= {max_year}' if max_year else '']
    where = ' AND '.join(y for y in years if y) or 'TRUE'
    observer = 'CASE WHEN observer = 0 THEN hash(dataset_key)::UBIGINT ELSE observer::UBIGINT END'
    weight = f'pow(0.5, ({ref_year} - year) / {half_life})'
    start = time.time()

    # Bulk uploads: some datasets file a whole survey under one observer name, e.g. a
    # national garden bird count with tens of thousands of gardens on one weekend. As
    # observer-days, all gardens of a cell would merge into one list that holds every
    # species seen in any of them. Records of an observer in BULK_CELLS or more cells on
    # one date are left out of counts and effort.
    for i in range(chunks):
        part = f'AND observer % {chunks} = {i}' if chunks > 1 else ''
        con.execute(('CREATE TABLE bulk AS' if i == 0 else 'INSERT INTO bulk') + f""" SELECT observer, year, month, day FROM (
                SELECT DISTINCT observer, year, month, day, {h3_parent_sql(H3_RES)} AS cell
                FROM read_parquet({files!r}) WHERE {where} AND observer <> 0 {part})
            GROUP BY ALL HAVING count(*) >= {BULK_CELLS}""")
    print(f'bulk uploads: {con.execute("SELECT count(*) FROM bulk").fetchone()[0]} observer-dates in {BULK_CELLS}+ cells '
          f'left out', f'{time.time() - start:.0f} s', flush=True)
    not_bulk = 'ANTI JOIN bulk USING (observer, year, month, day)'

    region = h3_parent_sql(2)
    if has_names:
        # names that belong to exactly one model species
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{species_csv}', all_varchar=true)")
                .fetchall()]
        alias = (f"""UNION SELECT DISTINCT trim(unnest(string_split(aliases, '|'))) AS name, birdnet_id
                    FROM read_csv_auto('{species_csv}', all_varchar=true) WHERE aliases IS NOT NULL"""
                 if 'aliases' in cols else '')
        con.execute(f"""CREATE TABLE names AS
            SELECT name, min(birdnet_id) AS birdnet_id
            FROM (SELECT scientific_name AS name, birdnet_id FROM read_csv_auto('{species_csv}', all_varchar=true)
                  {alias})
            WHERE name IS NOT NULL AND name <> '' GROUP BY 1 HAVING count(DISTINCT birdnet_id) = 1""")
        # Subspecies raised to species: genus + subspecies epithet names a model species
        # ("Corvus corone cornix" -> Corvus cornix). Per region, these records also decide
        # where the plain binomial means which species: where most records of "Corvus corone"
        # with a subspecies are cornix, the ones without are Hooded Crows too. Only trinomials
        # that GBIF knows count (known_trinomial_sql).
        name_of = 'n.birdnet_id'
        joins = 'LEFT JOIN names n USING (name)'
        if has_subsp:
            trinomial = "split_part(m.name, ' ', 1) || ' ' || m.subsp"
            known = ('AND ' + known_trinomial_sql('k.species_key') if 'taxon_key' in map_cols else '')
            con.execute(f"""CREATE TABLE name_vote AS
                SELECT m.name, {region} AS region, s.birdnet_id, count(*) AS c, 'subspecies' AS kind
                FROM read_parquet({files!r}) m JOIN names s ON s.name = {trinomial}
                LEFT JOIN (SELECT birdnet_id, min(species_key) AS species_key FROM tax GROUP BY 1) k
                  ON k.birdnet_id = s.birdnet_id
                WHERE {where} AND m.subsp IS NOT NULL {known} GROUP BY ALL""")
            # Datasets on an older taxonomy report a split species under the lumped name
            # without a subspecies ("Setophaga petechia" for the American Yellow Warbler).
            # Two more kinds of record vote on such a name: records under the name of a
            # species split from it ("Setophaga aestiva"), and its records with a subspecies
            # that is not a model species.
            con.execute("""CREATE TABLE split AS
                SELECT DISTINCT v.name AS parent, v.birdnet_id AS child FROM name_vote v
                LEFT JOIN names n USING (name) WHERE n.birdnet_id IS DISTINCT FROM v.birdnet_id""")
            if name_evidence:
                # votes from outside the download (NAME_EVIDENCE): places where a species was
                # recorded under the model's taxonomy, counted per region for the reported
                # name that covers it
                con.execute(f"""CREATE TABLE evidence AS
                    SELECT name, ('0x' || region)::BIGINT::UBIGINT AS region, birdnet_id, n::BIGINT AS c
                    FROM read_csv_auto('{name_evidence}', all_varchar=true)""")
                con.execute("""INSERT INTO split SELECT DISTINCT e.name, e.birdnet_id FROM evidence e
                    LEFT JOIN names n USING (name) WHERE n.birdnet_id IS DISTINCT FROM e.birdnet_id
                      AND (e.name, e.birdnet_id) NOT IN (SELECT (parent, child) FROM split)""")
                con.execute("INSERT INTO name_vote SELECT name, region, birdnet_id, c, 'evidence' FROM evidence")
            # other subspecies: the species of the record's key if that species is one the
            # name can mean ("Anser fabalis rossicus" has the key of the Tundra Bean Goose,
            # Anser serrirostris), else the name's own species. A key alone does not make a
            # link: GBIF files some subspecies under a species they no longer belong to.
            con.execute(f"""INSERT INTO name_vote
                SELECT m.name, {region} AS region, coalesce(p.child, n.birdnet_id) AS birdnet_id, count(*) AS c,
                       'other subspecies' AS kind
                FROM read_parquet({files!r}) m LEFT JOIN names n ON n.name = m.name
                LEFT JOIN tax t ON t.species_key = m.species_key
                LEFT JOIN split p ON p.parent = m.name AND p.child = t.birdnet_id
                WHERE {where} AND m.subsp IS NOT NULL AND coalesce(p.child, n.birdnet_id) IS NOT NULL
                  AND m.name IN (SELECT parent FROM split)
                  AND {trinomial} NOT IN (SELECT name FROM names) GROUP BY ALL""")
            con.execute(f"""INSERT INTO name_vote
                SELECT p.parent, {region} AS region, p.child, count(*) AS c, 'split name' AS kind
                FROM read_parquet({files!r}) m JOIN names n ON n.name = m.name
                JOIN split p ON p.child = n.birdnet_id AND p.parent <> m.name
                WHERE {where} GROUP BY ALL""")
            # A subspecies record names a split species only within SUBSP_KM of a region where that
            # species is recorded under its own name or in recordings: 326 records of "Ixobrychus
            # minutus dubius" from 21 European datasets are Little Bitterns, not the Black-backed
            # Bittern of Australia. They neither vote nor go to the split species. A species
            # without such records keeps its subspecies records.
            anchors = {}
            for lumped, bid, reg in con.execute("""SELECT DISTINCT name, birdnet_id, region FROM name_vote
                    WHERE kind IN ('split name', 'evidence')""").fetchall():
                anchors.setdefault((lumped, bid), []).append(h3.cell_to_latlng(h3.int_to_str(reg)))
            anchors = {k: np.radians(np.array(a)) for k, a in anchors.items()}
            far = []
            for lumped, bid, reg in con.execute("""SELECT DISTINCT v.name, v.birdnet_id, v.region FROM name_vote v
                    LEFT JOIN names n USING (name)
                    WHERE v.kind = 'subspecies' AND n.birdnet_id IS DISTINCT FROM v.birdnet_id""").fetchall():
                a = anchors.get((lumped, bid))
                if a is not None:
                    lat, lng = np.radians(h3.cell_to_latlng(h3.int_to_str(reg)))
                    hav = np.sin((a[:, 0] - lat) / 2) ** 2 + np.cos(lat) * np.cos(a[:, 0]) * np.sin((a[:, 1] - lng) / 2) ** 2
                    if 12742 * np.arcsin(np.sqrt(hav.min())) > SUBSP_KM:
                        far.append((lumped, reg, bid))
            con.execute('CREATE TABLE far_subsp (name VARCHAR, region UBIGINT, birdnet_id VARCHAR)')
            if far:
                con.executemany('INSERT INTO far_subsp VALUES (?, ?::UBIGINT, ?)', far)
                con.execute("""DELETE FROM name_vote v WHERE kind = 'subspecies'
                    AND (name, region, birdnet_id) IN (SELECT (name, region, birdnet_id) FROM far_subsp)""")
            print(f'subspecies records far from their species: {len(far)} name-region-species triples left out', flush=True)
            # A dataset that reports a species split from the name under its own name does not
            # lump: eBird has "Phylloscopus ibericus", so its "Phylloscopus collybita" is the Common
            # Chiffchaff. Such datasets' records of the name without a subspecies vote for the
            # name's own species, so a few records under the split name do not outvote them
            # ("Circus hudsonius" in Denmark, where "Circus cyaneus" is the Hen Harrier). Their
            # records under another name of that species vote as well: eBird reports the Kentish
            # Plover as "Anarhynchus alexandrinus", 50,000 records in Taiwan that say what the
            # plain "Charadrius alexandrinus" of other datasets is there.
            # Where several species were split from a name, a dataset's records vote in a region only
            # if it reports each split species found there (a tenth of the region's votes so far):
            # eBird's dataset reports the Bornean Forktail but files China's Northern Forktail under
            # "Enicurus leschenaulti"; 20 Iberian Tree Frog votes among 5,000 in western France do
            # not set aside the European Tree Frog records of datasets that report only the
            # Mediterranean one.
            con.execute(f"""CREATE TABLE splits_it AS
                SELECT m.dataset_key, n.birdnet_id FROM read_parquet({files!r}) m JOIN names n ON n.name = m.name
                WHERE {where} AND n.birdnet_id IN (SELECT child FROM split) GROUP BY ALL HAVING count(*) >= 5""")
            con.execute("""CREATE TEMP TABLE split_here AS
                SELECT name, region, child FROM (
                    SELECT name, region, child, c, sum(c) OVER (PARTITION BY name, region) AS total FROM (
                        SELECT name, region, birdnet_id AS child, sum(c) AS c FROM name_vote
                        GROUP BY name, region, birdnet_id))
                WHERE (name, child) IN (SELECT (parent, child) FROM split) AND 10 * c >= total""")
            con.execute("""CREATE TEMP TABLE own_names AS SELECT DISTINCT p.parent, o.name FROM split p
                JOIN names n ON n.name = p.parent JOIN names o ON o.birdnet_id = n.birdnet_id""")
            con.execute(f"""INSERT INTO name_vote
                SELECT name, region, birdnet_id, sum(c), 'own name' FROM (
                    SELECT m.dataset_key, a.parent AS name, {region} AS region, n.birdnet_id, count(*) AS c
                    FROM read_parquet({files!r}) m JOIN own_names a ON a.name = m.name JOIN names n ON n.name = a.parent
                    WHERE {where} AND m.subsp IS NULL AND (m.dataset_key, a.parent) IN (
                        SELECT (u.dataset_key, p.parent) FROM splits_it u JOIN split p ON p.child = u.birdnet_id)
                    GROUP BY ALL) o
                WHERE NOT EXISTS (SELECT 1 FROM split_here h WHERE h.name = o.name AND h.region = o.region
                    AND (o.dataset_key, h.child) NOT IN (SELECT (dataset_key, birdnet_id) FROM splits_it))
                GROUP BY ALL""")
            if domestic:
                # Pets and farm animals are recorded where people live. Where the wild species is
                # recorded under its own name or in recordings, records of its name without a
                # subspecies are of the wild species, however many domestic records surround them
                # (ferrets around the polecats of the Netherlands, dogs around the wolves of France).
                con.execute(f"""CREATE TEMP TABLE domestic AS
                    SELECT DISTINCT birdnet_id FROM read_csv_auto('{domestic}', all_varchar=true)""")
                dropped = con.execute("""DELETE FROM name_vote v WHERE v.birdnet_id IN (SELECT birdnet_id FROM domestic)
                    AND EXISTS (SELECT 1 FROM name_vote w JOIN names n ON n.name = w.name AND n.birdnet_id = w.birdnet_id
                        WHERE w.name = v.name AND w.region = v.region AND w.kind IN ('own name', 'evidence')
                          AND w.birdnet_id NOT IN (SELECT birdnet_id FROM domestic))""").fetchone()[0]
                print(f'domestic forms: {dropped} region votes left out where the wild species is recorded', flush=True)
            # A name that is no model species' name or alias belongs to a species outside the model
            # ("Limenitis camilla", the White Admiral, linked to the Southern White Admiral by a
            # subspecies record). Its records do not go to a related species by vote: through its
            # GBIF key, the votes of a few regions would carry all its records worldwide. They go
            # by their key alone, to the key's species if that is a model species.
            dropped = con.execute("DELETE FROM name_vote WHERE name NOT IN (SELECT name FROM names)").fetchone()[0]
            print(f'names outside the model: {dropped} region votes left out', flush=True)
            # the votes and the decisions, for review
            con.execute(f"""COPY (SELECT name, region, birdnet_id, kind, sum(c) AS votes FROM name_vote
                GROUP BY ALL ORDER BY ALL) TO '{out}/name_votes.parquet' (FORMAT parquet)""")
            # Recordings labelled in the model's taxonomy decide a region on their own when they
            # reach the vote rule: records under a split name follow the taxonomy of their
            # dataset, which may draw the split elsewhere ("Piaya mexicana" for Gulf-slope birds).
            evidence_rule = ("WHERE kind = 'evidence'" if name_evidence else 'WHERE FALSE')
            con.execute(f"""CREATE TABLE name_region_top AS
                SELECT name, region, arg_max(birdnet_id, c) AS birdnet_id, 'evidence' AS how
                FROM (SELECT name, region, birdnet_id, sum(c) AS c FROM name_vote {evidence_rule} GROUP BY ALL)
                GROUP BY ALL HAVING sum(c) >= 5 AND 2 * max(c) > sum(c)""")
            con.execute("""CREATE OR REPLACE TABLE name_vote AS
                SELECT name, region, birdnet_id, sum(c) AS c FROM name_vote GROUP BY ALL""")
            con.execute("""INSERT INTO name_region_top
                SELECT name, region, arg_max(birdnet_id, c) AS birdnet_id, 'vote' AS how FROM name_vote
                WHERE (name, region) NOT IN (SELECT (name, region) FROM name_region_top)
                GROUP BY ALL HAVING sum(c) >= 5 AND 2 * max(c) > sum(c)""")
            # A region without enough votes takes the species that the decided regions within
            # two rings of it voted for, if one has the majority: splits follow geography. A
            # decided region weighs with its votes for the species it went to.
            decided = {}
            for lumped, reg, bid, c in con.execute("""SELECT v.name, v.region, v.birdnet_id, t.c FROM name_region_top v
                    JOIN name_vote t USING (name, region, birdnet_id)""").fetchall():
                decided.setdefault(lumped, {})[h3.int_to_str(reg)] = (bid, c)
            # A region with fewer votes that all name one species keeps that species: neighbours
            # across a range boundary (the Andes, say) do not outvote its own records.
            few = con.execute("""SELECT name, region, any_value(birdnet_id) FROM name_vote
                WHERE (name, region) NOT IN (SELECT (name, region) FROM name_region_top)
                GROUP BY ALL HAVING sum(c) >= 2 AND count(DISTINCT birdnet_id) = 1""").fetchall()
            # A domestic form takes the records of a wild species' name only in a region decided by
            # its votes: two dog records do not make Norway's 2,500 "Canis lupus" records dogs.
            dom = {r[0] for r in con.execute('SELECT birdnet_id FROM domestic').fetchall()} if domestic else set()
            own = {(lumped, h3.int_to_str(reg)) for lumped, reg, _ in few}
            filled = [(lumped, reg, bid, 'few votes') for lumped, reg, bid in few if bid not in dom]
            for lumped, regions in decided.items():
                nearby = {}
                for reg, (bid, c) in regions.items():
                    first = set(h3.grid_disk(reg, 1))
                    for near_reg in h3.grid_disk(reg, 2):
                        if near_reg not in regions:
                            nearby.setdefault(near_reg, {}).setdefault(bid, 0.0)
                            nearby[near_reg][bid] += c if near_reg in first else c / 2
                for reg, votes in nearby.items():
                    best = max(votes, key=votes.get)
                    if 2 * votes[best] > sum(votes.values()) and (lumped, reg) not in own and best not in dom:
                        filled.append((lumped, h3.str_to_int(reg), best, 'neighbours'))
            if filled:
                con.executemany("INSERT INTO name_region_top VALUES (?, ?::UBIGINT, ?, ?)", filled)
            con.execute(f"COPY (SELECT * FROM name_region_top ORDER BY ALL) TO '{out}/name_regions.parquet' (FORMAT parquet)")
            changed = con.execute("""SELECT count(*), count(DISTINCT v.name) FROM name_region_top v
                                     LEFT JOIN names n USING (name) WHERE n.birdnet_id IS DISTINCT FROM v.birdnet_id""").fetchone()
            print(f'subspecies: {changed[1]} reported names mean another species in {changed[0]} regions',
                  f'{time.time() - start:.0f} s', flush=True)
            # For the same reason the region's species applies only to datasets with fewer than
            # 5 records under its name: eBird's "Phylloscopus collybita" is the Common Chiffchaff
            # also where the region went to the Iberian Chiffchaff.
            name_of = ('coalesce(CASE WHEN f.name IS NULL THEN s.birdnet_id END, '
                       'CASE WHEN u.birdnet_id IS NULL THEN v.birdnet_id END, n.birdnet_id)')
            joins = (f"""LEFT JOIN names s ON s.name = {trinomial}
                LEFT JOIN far_subsp f ON f.name = m.name AND f.region = {region} AND f.birdnet_id = s.birdnet_id
                LEFT JOIN name_region_top v ON v.name = m.name AND v.region = {region}
                LEFT JOIN splits_it u ON u.dataset_key = m.dataset_key AND u.birdnet_id = v.birdnet_id
                LEFT JOIN names n ON n.name = m.name""")
        # what the name-matched records of each species key are, per region; only records under a model
        # species' name count, so that a subspecies record does not make a key outside the model
        # (the White Admiral's) mean the species the subspecies became
        con.execute(f"""CREATE TABLE key_region AS
            SELECT species_key, {region} AS region, {name_of} AS birdnet_id, count(*) AS c
            FROM read_parquet({files!r}) m {joins}
            WHERE {where} AND species_key IS NOT NULL AND {name_of} IS NOT NULL AND n.birdnet_id IS NOT NULL
            GROUP BY ALL""")
        con.execute("""CREATE TABLE key_region_top AS
            SELECT species_key, region, arg_max(birdnet_id, c) AS birdnet_id FROM key_region GROUP BY ALL""")
        con.execute("""CREATE TABLE key_top AS
            SELECT species_key, arg_max(birdnet_id, c) AS birdnet_id
            FROM (SELECT species_key, birdnet_id, sum(c) AS c FROM key_region GROUP BY ALL) GROUP BY ALL""")
        moved = con.execute("""SELECT count(*) FROM key_top k JOIN tax t USING (species_key)
                                WHERE k.birdnet_id <> t.birdnet_id""").fetchone()[0]
        print(f'name matching: {con.execute("SELECT count(*) FROM key_top").fetchone()[0]} species keys explained by '
              f'reported names, {moved} of them assigned to another species than in the stage-2 table',
              f'{time.time() - start:.0f} s', flush=True)
        # A record without a name is reported under its key, so it means the key's own species
        # name; where that name is split by region, the region's vote applies as for a record
        # under that name (a lumping atlas lumps). Datasets that report the winning species by
        # name keep theirs, as above.
        keyed = ''
        if has_subsp:
            con.execute("""CREATE TABLE key_name AS SELECT t.species_key, s.scientific_name AS name
                FROM tax t JOIN read_csv_auto('{}', all_varchar=true) s USING (birdnet_id)""".format(species_csv))
            keyed = """CASE WHEN m.name IS NULL AND uk.birdnet_id IS NULL THEN vk.birdnet_id END, """
            joins_key = f"""LEFT JOIN key_name kn ON kn.species_key = m.species_key
            LEFT JOIN name_region_top vk ON vk.name = kn.name AND vk.region = {region}
            LEFT JOIN splits_it uk ON uk.dataset_key = m.dataset_key AND uk.birdnet_id = vk.birdnet_id"""
        else:
            joins_key = ''
        source = f"""(SELECT m.*, coalesce({name_of}, {keyed}r.birdnet_id, k.birdnet_id, t0.birdnet_id) AS bid
            FROM read_parquet({files!r}) m
            {joins}
            {joins_key}
            LEFT JOIN key_region_top r ON r.species_key = m.species_key AND r.region = {region}
            LEFT JOIN key_top k ON k.species_key = m.species_key
            LEFT JOIN tax t0 ON t0.species_key = m.species_key)"""
    else:
        source = f"(SELECT m.*, t0.birdnet_id AS bid FROM read_parquet({files!r}) m LEFT JOIN tax t0 USING (species_key))"

    # Species observer-days. Birds keep unmodeled species for the effort count. With a
    # shared non-bird effort that leaves out eBird's checklists, non-bird records from
    # that dataset are left out of the counts too, so that k <= n.
    nonbird_source = f"AND m.dataset_key <> '{EBIRD_DATASET}'" if effort in ('naturalist', 'modeled') else ''
    list_like = 'FALSE'
    if bird_source == 'tiered':
        # datasets whose bird records come as lists: many species per observer-day (observer,
        # date and cell, as in the counts; bulk uploads left out)
        # (records and observer-days per dataset in parts by observer: GROUP BYs spill to
        # disk, count(DISTINCT ...) does not)
        for i in range(chunks):
            part = f'AND ({observer}) % {chunks} = {i}' if chunks > 1 else ''
            con.execute(('CREATE TEMP TABLE ll_days AS' if i == 0 else 'INSERT INTO ll_days') + f"""
                SELECT dataset_key, sum(n) AS n, count(*) AS days FROM (
                    SELECT dataset_key, count(*) AS n
                    FROM read_parquet({files!r}) {not_bulk}
                    WHERE class_key = {AVES_CLASS_KEY} AND {where} {part}
                    GROUP BY dataset_key, {observer}, {h3_parent_sql(H3_RES)}, year, month, day)
                GROUP BY dataset_key""")
        con.execute(f"""CREATE TEMP TABLE list_like AS SELECT dataset_key FROM ll_days GROUP BY dataset_key
            HAVING sum(n) / sum(days) >= {LIST_LIKE} AND dataset_key <> '{EBIRD_DATASET}'""")
        print(f'list-like bird datasets (>= {LIST_LIKE} records per observer-day):',
              con.execute('SELECT count(*) FROM list_like').fetchone()[0], f'{time.time() - start:.0f} s', flush=True)
        list_like = 'm.dataset_key IN (SELECT dataset_key FROM list_like)'
    # Everything from here on is counted per cell and week, so it runs in parts by cell.
    cell_sql = h3_parent_sql(H3_RES)
    od_from = f"""FROM (SELECT * FROM {source} {not_bulk}) m LEFT JOIN grp_of t ON t.birdnet_id = m.bid
        WHERE {where} AND (m.class_key = {AVES_CLASS_KEY}
                           OR (t.birdnet_id IS NOT NULL AND t.grp <> 'Aves' {nonbird_source}))"""
    if bird_source in ('prefer-ebird', 'tiered') and chunks > 1:
        # needed by every part, so counted over all cells first
        con.execute(f"""CREATE TEMP TABLE in_ebird AS SELECT DISTINCT m.bid AS birdnet_id {od_from}
            AND m.dataset_key = '{EBIRD_DATASET}' AND m.bid IS NOT NULL""")
    rows = kept = 0
    for i in range(chunks):
        part = f'AND hash({cell_sql}) % {chunks} = {i}' if chunks > 1 else ''
        con.execute(f"""CREATE OR REPLACE TEMP TABLE od AS
            SELECT DISTINCT {cell_sql} AS cell, week, {'coalesce(m.species_key, -m.taxon_key)' if has_names else 'm.species_key'} AS species_key,
                   CASE WHEN m.class_key = {AVES_CLASS_KEY} THEN 'Aves' ELSE {other} END AS grp,
                   m.bid AS birdnet_id, year, month, day, {observer} AS obs, m.dataset_key = '{EBIRD_DATASET}' AS eb,
                   {list_like} AS ll
            {od_from} {part}""")
        rows += con.execute('SELECT count(*) FROM od').fetchone()[0]

        # Bird source: keep eBird's bird rows only, everywhere or where eBird has enough observer-days.
        if bird_source == 'ebird':
            con.execute("DELETE FROM od WHERE grp = 'Aves' AND NOT eb")
        elif bird_source in ('prefer-ebird', 'tiered'):
            # Species that eBird's dataset never reports (it leaves out sensitive species such
            # as the Great Green Macaw and the Gyrfalcon) keep their records from the other datasets.
            if chunks == 1:
                con.execute("CREATE TEMP TABLE in_ebird AS SELECT DISTINCT birdnet_id FROM od WHERE eb AND birdnet_id IS NOT NULL")
            lists = lambda flag: f"""SELECT cell, week FROM (SELECT DISTINCT cell, week, year, month, day, obs FROM od
                                        WHERE grp = 'Aves' AND {flag}) GROUP BY cell, week HAVING count(*) >= {min_ebird}"""
            con.execute(f"CREATE OR REPLACE TEMP TABLE eb_cw AS {lists('eb')}")
            con.execute(f"""DELETE FROM od WHERE grp = 'Aves' AND NOT eb
                AND (birdnet_id IS NULL OR birdnet_id IN (SELECT birdnet_id FROM in_ebird))
                AND (cell, week) IN (SELECT cell, week FROM eb_cw)""")
            if bird_source == 'tiered':
                # where eBird is thin: lists from eBird and the other list-like datasets, if they reach the same count
                con.execute(f"""DELETE FROM od WHERE grp = 'Aves' AND NOT (eb OR ll)
                    AND (birdnet_id IS NULL OR birdnet_id IN (SELECT birdnet_id FROM in_ebird))
                    AND (cell, week) NOT IN (SELECT cell, week FROM eb_cw)
                    AND (cell, week) IN ({lists('(eb OR ll)')})""")
        kept += con.execute('SELECT count(*) FROM od').fetchone()[0]

        # One observer-day counts once per species, also when the observer reported it to
        # several datasets or under several species keys.
        con.execute(f"""COPY (
            SELECT cell, week, grp, birdnet_id, count(*) AS k, sum({weight})::FLOAT AS k_w,
                   count(DISTINCT year) AS n_years, max(year) AS year_max
            FROM (SELECT DISTINCT cell, week, grp, birdnet_id, year, month, day, obs FROM od WHERE birdnet_id IS NOT NULL)
            GROUP BY cell, week, grp, birdnet_id
        ) TO '{out}/_species_{i}.parquet' (FORMAT parquet, COMPRESSION zstd)""")

        # Effort: distinct observer-days per group. For birds this includes unmodeled
        # species; for the other groups only modeled ones are in `od` to begin with.
        group_effort = f"""
            SELECT cell, week, grp, count(*) AS n, sum(w)::FLOAT AS n_w, max(n_species) AS n_species
            FROM (SELECT cell, week, grp, year, month, day, obs, any_value({weight}) AS w,
                         any_value(ns) AS n_species
                  FROM od JOIN (SELECT cell, week, grp, count(DISTINCT species_key) AS ns FROM od GROUP BY ALL)
                       USING (cell, week, grp)
                  WHERE {'TRUE' if effort == 'group' else "grp = 'Aves'"}
                  GROUP BY cell, week, grp, year, month, day, obs)
            GROUP BY cell, week, grp"""
        if effort in ('naturalist', 'modeled'):
            # All non-bird species share one effort: observer-days outside eBird's bird-only
            # checklists with any record (naturalist) or with a record of a modeled species
            # of any group, birds included (modeled).
            modeled_only = ('AND species_key IN (SELECT species_key FROM tax WHERE species_key IS NOT NULL)'
                            if effort == 'modeled' else '')
            group_effort += f"""
            UNION ALL
            SELECT cell, week, 'Other' AS grp, count(*) AS n, sum(w)::FLOAT AS n_w, NULL AS n_species
            FROM (SELECT DISTINCT {cell_sql} AS cell, week, year, month, day, {observer} AS obs,
                         {weight} AS w
                  FROM read_parquet({files!r}) {not_bulk}
                  WHERE {where} AND dataset_key <> '{EBIRD_DATASET}' {modeled_only} {part})
            GROUP BY cell, week"""
        con.execute(f"COPY ({group_effort}) TO '{out}/_effort_{i}.parquet' (FORMAT parquet, COMPRESSION zstd)")
        if chunks > 1:
            print(f'part {i + 1}/{chunks} done', f'{time.time() - start:.0f} s', flush=True)
    con.execute('DROP TABLE od')
    print('observer-day rows', rows, f'{time.time() - start:.0f} s', flush=True)
    if bird_source != 'all':
        print(f'bird source {bird_source}: {kept} rows kept', flush=True)

    for name in ('species', 'effort'):
        parts = [out / f'_{name}_{i}.parquet' for i in range(chunks)]
        con.execute(f"""COPY (SELECT * FROM read_parquet({[str(p) for p in parts]!r}))
            TO '{out}/{name}_res{H3_RES}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        for p in parts:
            p.unlink()
        n = con.execute(f"SELECT count(*) FROM '{out}/{name}_res{H3_RES}.parquet'").fetchone()[0]
        print(f'{name}_res{H3_RES}.parquet: {n} rows')
    print(f'done in {time.time() - start:.0f} s from {len(files)} files')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('map_dir', help='stage-1 output directory')
    parser.add_argument('species_csv', help='stage-2 species table (birdnet_id, taxon_group, gbif_key)')
    parser.add_argument('out', help='output directory')
    parser.add_argument('--half-life', type=float, default=10.0, help='years until an observer-day counts half')
    parser.add_argument('--ref-year', type=int, default=2026, help='year that counts fully')
    parser.add_argument('--min-year', type=int, default=0, help='drop records before this year (0 = keep all)')
    parser.add_argument('--max-year', type=int, default=0, help='drop records after this year (0 = keep all)')
    parser.add_argument('--effort', default='naturalist', choices=['naturalist', 'modeled', 'group'],
                        help='effort of non-bird species: all naturalist observer-days, naturalist '
                             'observer-days with a modeled species, or their own group')
    parser.add_argument('--bird-source', default='tiered', choices=['tiered', 'prefer-ebird', 'ebird', 'all'],
                        help="birds from eBird where a cell and week has at least --min-ebird eBird "
                             "observer-days, else from eBird and list-like datasets where those reach it, else "
                             "from every dataset; prefer-ebird: without the middle step; ebird: eBird's "
                             "checklists only; all: every dataset")
    parser.add_argument('--min-ebird', type=int, default=5, help='observer-days needed by prefer-ebird and tiered')
    parser.add_argument('--name-evidence', help='CSV (name, region, birdnet_id, n): records of a model species '
                        'in an H3 resolution-2 region that vote on what a reported name means there')
    parser.add_argument('--domestic', help='CSV with a birdnet_id column: domestic forms, which get no name '
                        'votes in a region where the wild species is recorded under its own name')
    parser.add_argument('--limit-files', type=int, default=0, help='read only the first N parts (tests)')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--mem', default='24GB', help='DuckDB memory limit')
    parser.add_argument('--temp-limit', default='300GB', help='DuckDB spill space limit')
    parser.add_argument('--chunks', type=int, default=1, help='run the large steps in this many parts by '
                        'observer and by cell; the result is the same, spill space shrinks about in proportion')
    args = parser.parse_args(argv)
    build(args.map_dir, args.species_csv, args.out, half_life=args.half_life, ref_year=args.ref_year,
          min_year=args.min_year, max_year=args.max_year, effort=args.effort, bird_source=args.bird_source,
          min_ebird=args.min_ebird, name_evidence=args.name_evidence, domestic=args.domestic, threads=args.threads,
          mem=args.mem, temp_limit=args.temp_limit, limit_files=args.limit_files, chunks=args.chunks)


if __name__ == '__main__':
    main()
