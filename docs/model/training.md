# Training

Training has two steps. A teacher learns encounter rates from the records, using
coordinates, week and habitat. A student, the released model, learns the teacher's
predictions from coordinates and week alone. The release uses three teachers that
differ in the seed; the student learns their mean.

```bash
for seed in 2 3 4; do
    python train_teacher.py data/train.npz runs/teacher --tag teacher$seed --seed $seed \
        --benchmark data/benchmark/bench_20k --habitat-table data/ee/habitat_res5.parquet
done

python distill.py data/train.npz runs/teacher/teacher2.pt data/ee/habitat_res5.parquet runs/student \
    --more-teachers runs/teacher/teacher3.pt runs/teacher/teacher4.pt --tag student --seed 2 \
    --focus 0.5 --pool-km 10 --pool-pelagic 0.1 \
    --season-envelope 3 --season-min-count 3 --season-dark --season-sectors 30 \
    --population data/ee/population_res5.parquet --benchmark data/benchmark/bench_20k --int8-check

python package.py runs/student/student.pt taxonomy.csv data/ubiquitous.csv release \
    --name BirdNET+_Geomodel_V4.1_Global_17K
```

These commands are the release recipe. The defaults cover the rest: teacher c = 40 and twelve
epochs; student network scale 1.1, FiLM width 64, bottleneck 272, 16 coordinate
harmonics, range envelope 4°, the ocean rule and the profiles in `data/ubiquitous.csv`,
150,000 steps; score curve with slope 2.5 and anchor 0.3 % (0.1 % for non-birds). The release model
uses a training file built with the defaults of `pipeline.gbif_targets`: naturalist
effort and the tiered bird source ([GBIF records](../pipeline/gbif.md#effort)); the separate non-bird anchor
is described in [Scores](scores.md#a-separate-anchor-for-non-birds).

On one RTX 4090 a teacher takes about 55 minutes and the student about 35 with one
teacher at single points, longer with three teachers and `--pool-km`; the
benchmark evaluation at the end of each adds about ten minutes on the CPU. The
training file is held in memory (about 2 GB for the full data plus 3-4 GB during
batching).

## Why two models

A recording comes with a place and a time only, so the released model cannot take
habitat as an input. But habitat is what lets a model predict a species in places nobody has
recorded it: a teacher that has seen a warbler in many mountain forests will
predict it in the next mountain forest. Distillation hands this knowledge to a
model that only needs coordinates. The student is trained on the teacher's
predictions for every land cell on Earth and every week, not only where records
exist, so it fills the gaps the way the teacher would.

## Teacher

### Data and loss

A training row is one cell, week and group (birds, or all other species) with its
observer-day effort and the encounter rates of the species recorded there
([Training file](../pipeline/dataset.md)). The loss is binary cross-entropy against
those rates, summed over the species of the row's group and weighted per row by
effort:

$$
L = \frac{\sum_{\text{rows}} w \cdot \sum_{s \in \text{group}} \text{BCE}(z_s, r_s)}{\sum_{\text{rows}} w},
\qquad w = \frac{n}{n + c}
$$

Binary cross-entropy against a rate is the binomial log-likelihood per observer-day,
so the sigmoid of the output learns the rate itself. The weight saturates: a row
backed by one observer-day counts little, a row with 40 observer-days half, one with
360 nine tenths, and a cell with fifty thousand observer-days does not outweigh a
thousand cells with a few hundred (`--c 40`). Species of the other group
are masked out.

A larger c favors well-observed places. With six epochs, the teacher scores 80.8 on
the [benchmark](../evaluation/benchmark.md) at c = 15 and 81.2 at c = 40, its
student 79.6 and 80.2. In [held-out years](../evaluation/held_out_years.md), a larger
c ranks species slightly better in well-observed rows and slightly worse in sparse
ones: bird top-10 capture in rows with one to three observer-days is 0.373, 0.366
and 0.360 at c = 5, 15 and 40, while recall of regular species does not change.
Off-season leak and false rejections in the [filter study](../evaluation/filter_study.md)
did not change with c.

### Optimization

AdamW (learning rate 1e-3, weight decay 1e-4), one-cycle schedule, batches of 1,024
rows, gradient clipping at 5, twelve epochs. The model after the last epoch is kept.
A teacher stopped after six epochs is still improving: with twelve, its student scores
80.3 instead of 79.6 on the benchmark. In the same comparison, twelve epochs, c = 40
and the tiered bird source together gave 80.7, and the student hid fewer regular species
below 0.1 in well-observed places (0.48 % instead of 0.60 % of regular
species-cell-weeks), at the same filter study result.
Validation loss is lowest around the peak learning rate (a third into training), but a teacher kept
there spreads species into well-surveyed cells without records, and its student shows
them: on the benchmark, a student of the last epoch has 8,262 instead of 15,843 entries
scored >= 0.5 in cells where eBird has no record all year, at about the same rate of
hidden regular species (0.66 % instead of 0.62 %). Since no epoch is chosen by
validation loss, the validation blocks join the training data (with `--patience`, they
stay out). Otherwise a tenth of the world, in blocks of about 86,000 km², would be
predicted from habitat alone: well-surveyed places such as Fraser's Hill in Malaysia or
the Hula Valley in Israel lost species recorded on more than half of their eBird
checklists.
The output bias
starts at -5 (rate 0.007), since most species are absent from most rows.

### Evaluation

With `--benchmark`, the teacher is scored on the eBird benchmark at the end
([Benchmark](../evaluation/benchmark.md)); habitat features at the benchmark cells
come from `--habitat-table`. In that mode the test blocks join the training data
([Splits](../pipeline/dataset.md#splits)). `--holdout-km 150` removes every training
cell within 150 km of a benchmark cell for a strictly spatial test; give the
student the same `--holdout-km` (with `--benchmark`), so those records also stay out
of its range envelope and its list of marine species. Without
`--benchmark` the script reports, per group, log loss, top-10 capture, recall of
regular species and rank correlation on the test blocks, next to a baseline that
predicts each species' average rate everywhere.

## Student

### The pool

Each step draws 2,048 cells from the pool, every land cell of the habitat table
(about 540,000) plus every cell of the training file (sea cells with records
included), with a random week each. The teachers predict every species there, and
the student is fitted to their mean rate with binary cross-entropy. No records
are used in this step.

With `--focus 0.5`, half of the samples are drawn by observation effort (weight: the
square root of the effort of a training cell) and half uniformly over the pool, so the
student fits the places where people record more closely without giving up the rest.

### Several teachers and the neighbourhood mean

`--more-teachers` adds teachers trained on the same file with other seeds. Teacher
seeds move the benchmark score by up to 1.5 points; the mean of three is steadier than
any one of them.

`--pool-km 10` fits the student to the teachers' mean rate over the cell and six points
10 km around it. At a single point a teacher follows the local habitat, and a species
of a lake or coast a few kilometres away can fall below the filter line there. Each
sample takes the teachers at one of the seven points, drawn at random; the loss is
linear in the target, so its expectation is that of the mean. A point at sea or on ice
next to a land cell counts as the cell itself. With `--pool-pelagic 0.1`, species with
at least 10 % of their training rows at sea learn from the cell alone, so seabirds do
not reach inland.

### What is added to the teacher's predictions

**Range envelope** (`--envelope 4`). A species' target is set to zero more than four
degrees (1° bins: about 440 km north-south, less east-west away from the equator,
about 220 km at 60° N) from any of its records. Habitat matching alone
would put a species on every continent with a similar climate: a European forest
bird in the forests of Japan. The envelope keeps the teacher's habitat knowledge
local. Gaps of up to 100 bins enclosed by a species' envelope are filled, so that
places without observers inside a range (the Sahara interior, the Changtang plateau
in Tibet, the central Congo basin) are left to the teacher instead of being cut out.
Larger enclosed areas, such as a continent's interior ringed by the records of a
coastal bird, stay outside.

**Season limits** (`--season-envelope 3 --season-min-count 3 --season-dark
--season-sectors 30`). A teacher has no records to learn an absence from where nobody
reports in a season, and it keeps summer visitors through the winter in such places.
Two rules set targets to zero there, and only in cells without records of any group
within one degree in the week and two weeks either side, so they never override
observations. First, a species is limited to the latitudes its records reach in those
five weeks (the outermost one-degree bands with at least three records) plus three
degrees. Second, a species is set to zero in a box of 30 degrees longitude by 15
degrees latitude in weeks in which observers are active there and report it far less
often than its share over the year (at least 200 rows in the box over the year, at
least 50 rows of its group in the five weeks, and at most 0.05 times the expected
rows). The latitude limits are global per week, so a few wintering birds on one
continent would otherwise keep the same latitudes open on another.

**Humans and domestic animals** (`--ubiquitous`, `--population`). Their targets get a
floor that grows with population density and built-up area, on a profile per species:
humans from 0.30 on empty land to 0.50 in towns, domestic animals from 0.215-0.26 to
0.41-0.50 ([Scores](scores.md#humans-and-domestic-animals)).

**Ocean** (on by default, `--no-ocean` turns it off). Open-ocean cells (H3 resolution 3, more than 25 km from any
land) join the pool, and at sea every species except the marine ones is set to
zero. Marine species are those recorded in at least five open-ocean training rows.
Without this, the student interpolates freely over water and land species near a
coast spill hundreds of kilometers offshore. The land south of 60°S (H3 resolution 4,
resolution 6 within 1.5° of the pole, where longitude changes fast) is handled the same way: the habitat layers end at 57°S, the birds and seals of
Antarctica are marine species, and without these cells the student carried African
species down the same meridians onto the ice (Common Swift 0.89 at 85°S, Barn Swallow
0.59 at the South Pole).

Ice caps follow the same rule. Most of the Greenland ice sheet has no habitat data,
and its cells that do (at least 90 % permanent snow and ice) read as ice at sea level,
since the elevation layer has no values there. Without the rule, the student put
breeding birds on the ice sheet all year (Northern Wheatear 0.53 in January at 70.5°N
30.5°W) and whales and seals far inland. Land between 59°N and 78.5°N without habitat
data joins the pool (H3 resolution 4); there, on the Antarctic land and on habitat
cells covered by ice, only marine species keep their rates, and only within 50 km of
the sea. Farther inland on the ice every species is set to zero.

### Optimization

AdamW (learning rate 1e-3, weight decay 1e-5), one-cycle schedule, 150,000 steps.
The output bias starts at -6. The checkpoint holds the weights, the species list
(BirdNET ids), their eBird codes and the arguments.

### INT8

The INT8 ONNX file stores the weight matrices as int8 with one scale per
output channel, arithmetic in float32 ([Export](export.md)). This can be emulated
exactly in PyTorch by rounding the weights, and `--int8-check` scores the student
that way next to the float32 result. The difference in GeoScore is a few tenths.

## Switches for comparisons

| script | option | what it does |
|---|---|---|
| `train_teacher.py` | `--c` | effort at which a row has half weight (release: 40; see [Data and loss](#data-and-loss)) |
| | `--epochs 6` | half the training time |
| | `--patience N` | keep the epoch with the lowest validation loss, stop N epochs after it |
| | `--week-harmonics`, `--coord-harmonics`, `--scale` | network shape |
| `distill.py` | `--envelope 0` | no range envelope |
| | without `--more-teachers` | one teacher |
| | `--pool-km 0` | targets at the cell alone |
| | `--focus 0` | samples uniform over the pool |
| | without the `--season-*` options | no season limits |
| | `--no-ocean` | no ocean rule |
| | `--scale`, `--film`, `--bottleneck`, `--coord-harmonics` | network shape and size |
| `package.py` | `--nonbird-f0 0.003` | one anchor for all species |
| `pipeline.gbif_targets` | `--bird-source prefer-ebird` | birds from eBird or all datasets, without the list-like middle step |
| | `--effort group` | non-bird effort from the species' own group |
| | `--effort modeled` | non-bird effort from observer-days with a modeled species |
| | `--half-life` | recency weighting (large value = none) |

## Reproducibility

`--seed` fixes the batch order and initialization. Pairs of teachers that differ
only in the seed scored 77.5 and 76.6 on the benchmark at c = 5 (early stopping
picked epoch 3 in one run and epoch 2 in the other) and 78.9 and 77.4 at c = 40.
Two students distilled from the same teacher with different seeds differed by 0.02.
Differences between teachers of up to about 1.5 points can be seed noise, so
compare recipes on more than one teacher seed. The release training file, built with
the stricter list-like test of stage 3 (3,846 instead of 4,355 list-like datasets),
gives a student of 80.1 and a teacher of 81.4, against 80.7 and 81.5 for the same
recipe and seeds on the file built before.
