# Scores

## What a score means

A score ranks species by how often they are encountered at a place and time. Very
common species are at the top, rare ones at the bottom, and the score's course over
the year follows migration. It is not a probability of presence and not a range map.
Species that are easy to notice rank above secretive ones of the same abundance,
because they are encountered more often. For a filter of audio detections, that is
the right order.

The networks predict an encounter rate $r$, the share of eBird checklists (birds)
or naturalist observer-days (other groups) that report the species
([GBIF records](../pipeline/gbif.md#effort)). Rates span six orders of magnitude, from
0.5 for a blackbird in a European garden to 0.0001 for a once-a-decade vagrant. A
filter needs a number between 0 and 1 with a sensible line at 0.1, so releases map the
rate through a score curve:

$$
\text{logit}(\text{score}) = \text{logit}(a) + s \cdot (\log_{10} r - \log_{10} f_0)
$$

with $f_0 = 0.003$, $a = 0.1$ and $s = 2.5$. A species reported on 0.3 % of eBird checklists
scores 0.1, and every factor of ten in rate moves the score by 2.5 logit units.

| encounter rate | score |
|---|---|
| 0.0001 (1 in 10,000) | 0.003 |
| 0.001 | 0.03 |
| 0.003 | 0.10 |
| 0.01 | 0.29 |
| 0.03 | 0.58 |
| 0.1 | 0.83 |
| 0.3 | 0.94 |
| 1 | 0.98 |

Species seen on one eBird checklist in fifty sit in the middle of the range, species
seen on every third checklist near 0.95, and the long tail of rare visitors well below the
line. The slope decides how the common species spread over the top of the range. With
$s = 3$, every species on more than 15 % of eBird checklists would score 0.95 or more: on
the eBird benchmark, species that eBird has on 5-10 % of checklists would reach 0.95
in 16 % of their cell-weeks, against 0.6 % with $s = 2.5$. Decisions at the 0.1 line
are the same for any slope, since the anchor fixes which rate maps to 0.1. The curve is stored in the release checkpoint (`score_curve`) and applied
in the exported graph, so every format returns the same scores.
`model.io.rate_to_score` and `score_to_rate` convert between the two in Python.

### A separate anchor for non-birds

With `pipeline.gbif_targets --effort naturalist` or `modeled`, non-bird rates are
shares of all naturalist activity in a place, and species that are heard far more
often than photographed (many frogs and insects) end up with low rates.
`package.py` gives non-birds their own anchor (`--nonbird-f0`, default 0.001), so a non-bird
reported on 0.1 % of naturalist observer-days scores 0.1. Humans and domestic
animals keep the common anchor, because their floors were trained on it. The curve
stores one anchor per output (`f0_species`), and `convert.py`, `model.io` and the
[BirdNET model converter](https://github.com/birdnet-team/model-converter) apply it.
With `--nonbird-f0` equal to `--f0`, all species share the same anchor.

The V4 release uses the non-bird anchor. With the common anchor, much-heard frogs
such as the spring peeper stay below 0.1 (0.07 in New York in April). With the
non-bird anchor they reach 0.25, and non-birds take about 6 % of each place's top 20
(40 % with `--effort group`, 1 % with naturalist effort and the common
anchor). Much-photographed insects rise as well, which does no harm in a filter for
sounds.

## Humans and domestic animals

The human class is used to recognize speech: if someone is recording, there is a
human. Domestic animals can turn up wherever people live. Neither follows from
observation records. Both are listed in `data/ubiquitous.csv` and handled with
floors and caps. Each species has its own profile over population density (columns of the file):

| column | meaning |
|---|---|
| `floor` | score on empty land |
| `top` | score where the species reaches its full level |
| `full_at` | people per km² at which `top` is reached (log scale); 20 % built-up area counts as full |
| `city_loss` | score lost from 1,000 to 10,000 people per km² |

| | floor | top | full at | city loss |
|---|---|---|---|---|
| human | 0.30 | 0.50 | 100 | 0 |
| dog, cat | 0.255-0.26 | 0.49-0.50 | 100-150 | 0 |
| chicken (Red Junglefowl), honey bee | 0.245-0.25 | 0.47-0.48 | 50-80 | 0.04 |
| cattle, goat, horse, sheep | 0.23-0.24 | 0.42-0.46 | 30-50 | 0.08-0.10 |
| Brown Rat, Black Rat | 0.215-0.22 | 0.41-0.45 | 500 | 0 |

Livestock reaches its level in farmland and thins out in dense cities; rats need towns.
The levels differ by about 0.01 between species, so in a town they sit at
separate values, not at one shared cap.

During training, the student's targets are raised to the profile
([population](../pipeline/earthengine.md#population)). The exported model only sees
coordinates and week, so the release keeps `floor` as a constant floor and the
student learns the population-dependent part. Domestic animals are capped at their
`top`, so that they pass everywhere without topping a list. Species in the file
without any records (the domestic dog) are added as outputs.

## Choosing a threshold

The recommended line is 0.1. In the [filter study](../evaluation/filter_study.md)
on 2025 detections, it rejects about one in
a hundred confident detections and a quarter of the audio model's unlikely second
and third guesses. A lower line (0.05) rejects fewer true detections and fewer false
ones. A higher line does the opposite.
