# GBIF records

[GBIF](https://www.gbif.org) aggregates occurrence records from eBird, iNaturalist,
observation.org, national monitoring schemes, museum collections and many more.
Two stages turn a GBIF download into encounter rates.

## Stage 1: records

```bash
unzip -p gbif_download.zip occurrence.txt | python -m pipeline.gbif_map data/gbif_map --workers 8
```

The input is the `occurrence.txt` table of a Darwin Core Archive download, streamed
from the zip file. The module splits the stream into blocks (`--chunk-mb`, 256 MB by
default), parses each block in a worker process and writes one parquet part per
block. Each kept record becomes one row:

| column | type | meaning |
|---|---|---|
| `cell6` | uint64 | H3 cell at resolution 6 |
| `year`, `month`, `day` | int16, int8, int8 | date (`year` 0 = unknown) |
| `week` | int8 | model week 1-48 |
| `species_key` | int32 | GBIF species key (null if GBIF matched the name above species rank) |
| `taxon_key` | int32 | GBIF taxon key of the matched name (0 = unknown) |
| `name` | string | reported scientific name (`verbatimScientificName`), genus and epithet, subgenus dropped; none for hybrids |
| `subsp` | string | subspecies epithet of the reported name, if any |
| `class_key` | int32 | GBIF class key (212 = birds) |
| `dataset_key` | string | GBIF dataset key |
| `observer` | uint32 | hash of `recordedByID`, else `recordedBy` (0 = unknown) |
| `unc_m` | uint32 | coordinate uncertainty in meters (0 = unknown) |
| `n_ind` | int32 | individual count (0 = unknown) |

Records without coordinates, month or day are dropped, as are records with neither a
species key nor a two-word reported name, and records GBIF flags with geospatial
issues. `taxon_key` and `name` are read when the download has those columns. Per block, `_stats/part_*.json` counts what came in and
what was kept. Block boundaries depend only on the block size, so a run that stops
resumes at the next missing block.

This stage keeps the fields that later choices depend on (year, dataset, observer)
and nothing else. The grid, the definition of effort, the year window and the
recency weights are all set in stage 3, which reads these parts instead of the
multi-terabyte archive.

## Stage 3: encounter rates

```bash
python -m pipeline.gbif_targets data/gbif_map data/species.csv data/targets \
    --name-evidence data/name_evidence.csv
```

### Species of a record

GBIF's backbone and the BirdNET taxonomy disagree for recent splits and genus
changes. GBIF may lump two species the model keeps apart, or file a species under
its former genus, so a species key can stand for the wrong species or none. When
stage 1 kept the reported name, stage 3 assigns each record

1. by its reported name, if that is the scientific name or an alias of exactly one
   model species. A subspecies that is now a species is matched by genus and
   subspecies epithet: "Corvus corone cornix" is a Hooded Crow (*Corvus cornix*).
   Such records link the binomial to that species only if GBIF matched the trinomial
   as a name of its own, a subspecies or a synonym of the species it became. GBIF
   matched the two records of "Vireo olivaceus griseus" to the Red-eyed Vireo, as no
   such subspecies exists, so they do not link it to the White-eyed Vireo.
   A binomial without subspecies that has such a split species goes by a vote in the
   H3 resolution-2 region. Four kinds of record vote: records of the binomial with
   a subspecies that is a model species, records under the name of a species split
   from it, records of the binomial with any other subspecies, which count for
   the species of their GBIF key ("Anser fabalis rossicus" has the key of the Tundra
   Bean Goose, *Anser serrirostris*) or else for the binomial's own species, and
   records of the binomial without a subspecies from datasets with at least 5 records
   under the name of a species split from it, which count for the binomial's own
   species. Such a dataset does not lump, so its "Circus cyaneus" records in Denmark
   are Hen Harriers and outvote the few records there named "Circus hudsonius" (the
   Northern Harrier of the Americas). Their records under another name of the
   binomial's own species count too: eBird reports the Kentish Plover as "Anarhynchus
   alexandrinus", and its records in Taiwan show that the plain "Charadrius
   alexandrinus" of other datasets there are Kentish Plovers. The binomial goes to the species with the majority
   if there are at least 5 votes. eBird's checklists report the American Yellow
   Warbler as "Setophaga petechia"; where other datasets report "Setophaga aestiva",
   these records are American Yellow Warblers, and where they report Caribbean
   subspecies of *petechia*, Mangrove Warblers. The vote does not apply to a dataset
   that has records under the name of the species that won: eBird reports the
   Iberian Chiffchaff as "Phylloscopus ibericus", so its "Phylloscopus collybita"
   is the Common Chiffchaff everywhere;
2. without a reported name, by the name of its species key: where that name is split
   by region, the region's vote applies as above. A bird atlas that publishes GBIF's
   key for Northern Red-billed Hornbill in South Africa, where GBIF still lumps it with
   the Southern Red-billed Hornbill, reports Southern Red-billed Hornbills;
3. otherwise by its species key, to the model species that the name-matched records
   with that key belong to, in the same H3 resolution-2 region if there are any there
   and overall if not. A lumped key is split by place this way: moorhens in Europe,
   gallinules in the Americas;
4. otherwise by its species key through the stage-2 table.

#### Evidence for split names

eBird's checklists make up most bird records and carry no subspecies. For a split
that the other datasets do not show, nothing in the download says which species a
reported name means in a region: the Western Marsh Wren is reported as "Cistothorus
palustris" throughout. `--name-evidence` adds votes from outside the download: a CSV
`name, region, birdnet_id, n` with the number of records of a model species in an
H3 resolution-2 region, counted for the reported name that covers it.
`data/name_evidence.csv` holds these counts for 295 reported names. It is made from
the coordinates of sound recordings that are labelled in the model's taxonomy:

```bash
python -m pipeline.name_evidence data/gbif_map data/species.csv recordings.parquet data/name_evidence.csv \
    --splits data/name_splits.csv
```

The names and the species each can mean come from the subspecies records in the
stage-1 output and from `data/name_splits.csv` (`reported_name, scientific_name`),
which lists splits that no subspecies record shows, including former subspecies whose
trinomial GBIF does not know. Where these recordings alone
reach the vote rule (at least 5 and a majority), they decide the region: records under
a split name follow the taxonomy of their dataset, which can draw the split elsewhere
(records named "Piaya mexicana" in Veracruz, where the model's Mexican Squirrel Cuckoo
does not occur). A region with fewer votes, all for one species, takes that species.
Any other region without enough votes takes the species that the decided regions
within two rings of it went to, each weighted by its votes for that species, if one
has the majority.

Domestic forms split from a wild species need one more rule. Pets are recorded where
people live, so in the Netherlands many records of "Mustela putorius furo" (Domestic
Ferret) surround the plain "Mustela putorius" records of polecats, and in France
records of "Canis familiaris" outnumber those of wolves. `--domestic data/domestic_forms.csv`
lists the domestic forms (dog, cat, ferret). They get no votes in a region where the
wild species has records under its own name or recordings, so there the plain name
stays with the wild species. Elsewhere, for example for "Mustela putorius" in New Zealand,
where only feral ferrets live, the votes stand. A domestic form takes a region only by
the vote rule, not with fewer votes or from its neighbours: two dog records in Norway
leave its "Canis lupus" records with the wolf.

A name that is no model species' name or alias belongs to a species outside the model.
"Limenitis camilla" (White Admiral) is linked to the Southern White Admiral by a
subspecies record, and "Junonia coenia" (Common Buckeye) to the Gray Buckeye. Such a
name casts no votes, and its records do not teach what its GBIF key means. Its records
go by their key: to the key's species if that is a model species, otherwise nowhere.
Votes in a few regions would otherwise carry all records of the key to the related
species, worldwide.

A subspecies label can also be wrong. 21 European datasets file 326 Little Bitterns as
"Ixobrychus minutus dubius", the subspecies that became the Black-backed Bittern of
Australia. A record with a subspecies epithet names a split species only within
3,000 km of a region where that species is recorded under its own name or in
recordings. Farther away it neither votes nor goes to the split species. A split
species without such records keeps all its subspecies records.

Stage 3 writes the votes and the decisions next to the targets for review:
`name_votes.parquet` (`name, region, birdnet_id, kind, votes`, with `kind` one of
`subspecies`, `split name`, `other subspecies`, `own name`, `evidence`) and `name_regions.parquet`
(`name, region, birdnet_id, how`, with `how` one of `evidence`, `vote`, `few votes`, `neighbours`). Regions
are H3 resolution-2 indexes.

### Observer-days

The unit of evidence is the observer-day: one observer, one date, one resolution-5
cell. Twenty records of a species by one person on one day count once. Records
without an observer count as one observer-day per dataset, date and cell. An
observer with records in 20 or more cells on one date is a bulk upload under one
name, such as a national garden bird count, not a person. Those records are left
out: as one observer-day per cell they would merge many gardens into one list. For each
species, cell and week:

- `k`: observer-days on which the species was recorded
- `n`: observer-days of effort (below)
- `k / n`: the encounter rate

### Effort

What counts as effort determines what a zero means.

**Birds** use every bird observer-day, including species the model does not cover.
Most bird records come from complete checklists (eBird), on which any species seen
or heard would have been reported, so a bird missing from many observer-days in a
cell is rare there. This makes the bird rate close to eBird's checklist frequency.

Records from platforms for single observations do not work that way: people tend to
report notable birds (a sparrowhawk, a flock of bramblings) and leave out common
ones, so an observer-day with only a sparrowhawk makes it look common. With
`--bird-source prefer-ebird`, birds, species and effort alike, are counted from
eBird's checklists in every cell and week with at least five eBird observer-days
(`--min-ebird`), and from all datasets elsewhere, so places with few checklists keep
their data. Species that eBird's dataset never reports (it leaves out sensitive
species) keep their records from the other datasets everywhere. Against counting
birds from all datasets (`--bird-source all`), this lowers wrongly rejected
detections in the [filter study](../evaluation/filter_study.md) from 1.0 to 0.8 %
and regular species hidden below 0.1 from 0.90 to 0.80 %. `--bird-source ebird`
uses eBird's checklists only.

The default, `--bird-source tiered`, adds a middle step for cells and weeks where eBird is thin:
birds come from eBird and the other list-like datasets, those with at least 15 bird
records per observer-day (national checklist portals, bird atlases; records without
an observer count per cell and date, bulk uploads aside), if together
they reach `--min-ebird` observer-days, and from all datasets only where they do
not. In rural eastern Germany, where single-observation platforms outnumber eBird
two to seven times, they report the Common Blackbird on 2-9 % of observer-days
against 37-66 % on eBird and 17-43 % on the national checklist portal. Against
`prefer-ebird`, the tiered source brings the student's rates of common breeding birds
in eastern Germany closer to eBird (Common Nightingale in Lusatia 31 % instead of
17 % of checklists, eBird 37 %) at the same filter study result.

**Other species** use, with `--effort naturalist` (the default), all observer-days with any record
of any taxon outside eBird's bird-only checklists. A frog's rate is then the share
of naturalist activity in the cell that included the frog. This puts mammals,
insects, frogs and fish on one scale, and a cell with plenty of naturalists but no
record of a species gives it real zeros.

`--effort modeled` narrows that to observer-days with a record of a species the
model covers (any group, birds included), so a day spent photographing plants or
fungi does not count against a frog. It is about a fifth smaller than the
naturalist effort and lifts non-bird rates a little (on the benchmark places,
insects at 0.1 or more go from 5.8 to 7.7 per place and week, amphibians from 2.3
to 3.2). With either shared effort, non-bird records from eBird's dataset are left
out of the counts as they are of the effort.

`--effort group` counts only observer-days with a modeled species of the same group
(mammals for mammals, and so on). It inflates small groups: when a group has a
handful of modeled species, its effort is mostly their own records, and their rates
are close to 1 wherever they are recorded at all. A crab recorded on most crustacean
observer-days then looks as common as the most common bird. This option is kept for
comparison.

### Recency

Each observer-day counts `0.5 ** ((ref_year - year) / half_life)` in the weighted
columns `k_w` and `n_w` (half-life 10 years, reference year 2026 by default). Ranges
shift and observer behavior changes, so recent records describe the present better.
`--max-year` drops later records and `--min-year` earlier ones, for testing on years
the model has not seen ([Held-out years](../evaluation/held_out_years.md)).

### Output

| file | columns |
|---|---|
| `species_res5.parquet` | `cell, week, grp, birdnet_id, k, k_w, n_years, year_max` |
| `effort_res5.parquet` | `cell, week, grp, n, n_w, n_species` |

`grp` is `Aves` for birds and the taxon group (or `Other` with naturalist or modeled effort)
for the rest. The stage runs in [DuckDB](https://duckdb.org); `--mem`, `--threads`
and `--temp-limit` bound memory, cores and spill space. The full GBIF download gives about
2 billion observer-day rows, which spill about 100 GB with a few GB of memory. `--chunks N` runs
the large steps in N parts, by observer for the bulk-upload and list-like checks and by cell for
the counts, with the same result and about 1/N of the spill.
