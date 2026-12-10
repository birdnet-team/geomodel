"""Train the student: coordinates and week -> encounter rate, learned from the teacher.

    python distill.py data/train.npz runs/teacher/teacher.pt data/ee/habitat_res5.parquet runs/student \\
        --population data/ee/population_res5.parquet --benchmark data/benchmark/bench_20k --int8-check

The defaults give the release network (scale 1.1, FiLM width 64, bottleneck 272,
16 coordinate harmonics), envelope 4°, the ocean rule, the profiles in data/ubiquitous.csv
and 150,000 steps. The release also uses three teachers, ``--focus``, ``--pool-km`` and the
``--season-*`` options; docs/model/training.md has the command.

A recording comes with a place and a time only, so the released model cannot take habitat as an
input. The teacher can (``train_teacher.py``); the student learns to reproduce the
teacher's predictions from coordinates and week alone.

Each step draws a batch of cells from the **pool** (every land cell of the habitat
table plus every cell of the training file, sea included) with random weeks, asks
the teacher for all species there, and fits the student to those rates with BCE.
No raw records are used in this step.

Three options change the teacher's targets:

* ``--envelope R``: a species' target is set to 0 more than R degrees (1° bins)
  from any of its records, so the teacher's habitat matching cannot put a species
  on another continent with a similar climate.
* ``--ubiquitous``: humans and domestic animals get a minimum score that grows with
  population density and built-up area, each species on its own profile from the
  file (humans 0.30-0.50, domestic animals 0.215-0.50), whether or not the training
  data have them. Species listed there
  without data (e.g. the domestic dog) are added as outputs.
* the ocean rule (on unless ``--no-ocean``): open-ocean cells, the land of
  Antarctica and Arctic ice caps without habitat data join the pool. There, and on
  habitat cells covered by permanent ice, only marine species (recorded repeatedly in
  open-ocean training cells) keep their rates, so land species do not spill offshore
  or onto the ice; on ice more than 50 km from the sea no species does.

``--pool-km R`` fits the student to the teacher's mean rate over the cell and 6 points
R km around it, before these rules apply. At one point the teacher follows the local
habitat, and a species of a wetland or coast a few km away can fall below the filter line
there. Each sample takes the teacher at one of the 7 points, drawn at random; BCE is
linear in the target, so the expected loss is that of the mean. A point outside the
land and training cells (open sea, mostly) counts as the cell itself, and so does a point
at sea or on ice next to a land cell, so pelagic species (storm petrels, albatrosses) do
not reach the coast. ``--pool-elev M`` does the same for a point more than M metres
above or below the cell, so highland species do not reach the valleys. With
``--pool-pelagic S``, species with at least the share S of their training rows at sea
(storm petrels, albatrosses, shearwaters: 0.3-0.6; terns and shorebirds: below 0.1) learn
from the cell only, with weight 7 at the cell and 0 at the other points, so their
expected loss is that of the cell's rate.

``--more-teachers`` adds teachers trained on the same file with other seeds; the
student learns their mean rate. Teacher seeds move the benchmark score by up to 1.5
points, and the mean of several is steadier than any one of them.

``--ema D`` also writes ``TAG_ema.pt``: an exponential moving average of the student's
weights (decay D per step) over the second half of training, scored the same way.

``--holdout-km`` leaves records near benchmark cells out of the envelope and the
marine species, for a strictly spatial test with a teacher trained the same way.

``--benchmark`` scores the student on the eBird benchmark when done; ``--int8-check``
also scores it as the INT8 export runs it (weights stored as int8 per output
channel, arithmetic in float32; ``convert.py --formats onnx_int8``).

Writes ``OUT_DIR/TAG.pt`` and ``OUT_DIR/TAG.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.io import DEFAULT_CURVE, curve_terms, habitat_embedding, load as load_checkpoint
from model.model import create_model
from training.data import TrainingData
from training.ocean import (ANTARCTIC, antarctic_cells, ice_cap_cells, ice_mask, marine_species, ocean_cells, open_ocean,
                            sea_share)
from training.ubiquitous import load_ubiquitous, profile_scores


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('data', help='training file (pool cells, species, envelope)')
    p.add_argument('teacher', help='teacher checkpoint')
    p.add_argument('--more-teachers', nargs='+', default=[], metavar='CHECKPOINT',
                   help='more teachers on the same training file (other seeds); the targets are the mean rate')
    p.add_argument('habitat', help='habitat table (pool of land cells)')
    p.add_argument('out', help='output directory')
    p.add_argument('--tag', default='student')
    # network
    p.add_argument('--scale', type=float, default=1.1, help='model size (1.0: 512-wide, 4 blocks)')
    p.add_argument('--coord-harmonics', dest='harmonics', type=int, default=16, help='coordinate harmonics')
    p.add_argument('--week-harmonics', type=int, default=8)
    p.add_argument('--bottleneck', type=int, default=272, help='width before the output layer (size budget)')
    p.add_argument('--film', type=int, default=64, help='width of the week (FiLM) generators')
    p.add_argument('--encoder-blocks', type=int, help='encoder residual blocks, conditioned on the week '
                                                       '(default: 4 scaled by --scale)')
    p.add_argument('--head-blocks', type=int, help='species-head residual blocks, without week conditioning; '
                                                    '0 is allowed (default: 2 scaled by --scale)')
    # optimization
    p.add_argument('--steps', type=int, default=150_000)
    p.add_argument('--batch-size', type=int, default=2048)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--focus', type=float, default=0.0,
                   help='share of samples drawn by observation effort instead of uniformly over the pool (0 = uniform)')
    p.add_argument('--focus-power', type=float, default=0.5,
                   help='with --focus: sampling weight = lists per training cell to this power')
    # targets
    p.add_argument('--envelope', type=int, default=4, help='range envelope radius in degrees (0 = off)')
    p.add_argument('--ubiquitous', default='data/ubiquitous.csv',
                   help="humans and domestic animals with their score profiles ('' for none)")
    p.add_argument('--population', help='population table (pipeline.earthengine population), for the floors')
    p.add_argument('--no-ocean', dest='ocean', action='store_false', help='no ocean rule (training/ocean.py)')
    p.add_argument('--season-envelope', type=float, default=0.0,
                   help='limit each species to the latitudes its records reach in the week (+-2 weeks) plus '
                        'this margin in degrees, where its group\'s records reach further (0 = off)')
    p.add_argument('--season-min-count', type=int, default=0,
                   help='with --season-envelope: the latitudes reached are the outermost one-degree bands with at least '
                        'this many records of the species (0 = the 1 %% and 99 %% quantiles of its records)')
    p.add_argument('--season-dark', action='store_true',
                   help='with --season-envelope: limit only where no records of any group lie within one degree '
                        'in the week (+-2 weeks), so the limit never overrides observations')
    p.add_argument('--season-sectors', type=float, default=0.0,
                   help='with --season-envelope: also set a species to 0 in weeks it is seasonally absent from a '
                        'box this many degrees of longitude wide and 15 degrees of latitude high (sector_absence), '
                        'e.g. summer visitors in winter where observers report none (0 = off)')
    p.add_argument('--pool-km', type=float, default=0.0,
                   help='fit the mean teacher rate over the cell and 6 points this many km around it, each with '
                        'the habitat of the pool cell it falls in; one point drawn per sample (0 = the cell alone)')
    p.add_argument('--pool-elev', type=float, default=0.0,
                   help='with --pool-km: a point whose cell lies more than this many metres above or below the cell '
                        'counts as the cell itself (0 = no limit)')
    p.add_argument('--pool-pelagic', type=float, default=1.0,
                   help='with --pool-km: species with at least this share of their training rows at sea learn from the '
                        'cell only, not from the points around it (1 = all species pooled)')
    p.add_argument('--score-weight', type=float, default=0.0,
                   help='weight of a second loss on the scores (score curve applied to both rates), which '
                        'counts errors at low rates on the scale a filter line uses (0 = off)')
    # evaluation
    p.add_argument('--ema', type=float, default=0.0,
                   help='also write TAG_ema.pt, the moving average of the weights over the second half (decay per step)')
    p.add_argument('--benchmark', help='eBird benchmark prefix')
    p.add_argument('--holdout-km', type=float, default=0.0,
                   help='leave records this close to benchmark cells out of the envelope and the marine '
                        'species (use with a teacher trained with the same --holdout-km)')
    p.add_argument('--int8-check', action='store_true', help='also score with int8 weights')
    p.add_argument('--results', help='append a one-line summary to this JSONL file')
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# INT8 emulation
# ---------------------------------------------------------------------------

def fake_quant(v: torch.Tensor, dim: int) -> torch.Tensor:
    """Symmetric INT8 rounding with one scale per slice along ``dim``."""
    scale = v.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8) / 127.0
    return (v / scale).round().clamp(-127, 127) * scale


def int8_layers(model: nn.Module, min_size: int = 0) -> list[nn.Linear]:
    return [m for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and not n.startswith('env_head') and m.weight.numel() >= min_size]


@torch.no_grad()
def quantize_weights(model: nn.Module) -> None:
    """Round weights as the ONNX INT8 export stores them (matrices of >= 4096 values, per output channel)."""
    for m in int8_layers(model, min_size=4096):
        m.weight.copy_(fake_quant(m.weight, 1))


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def envelope_mask(data: TrainingData, radius: int, skip_cells: np.ndarray | None = None,
                  max_gap: int = 100) -> torch.Tensor:
    """``[species, 180, 360]`` True within ``radius`` one-degree bins of any record of the species.

    Gaps of up to ``max_gap`` bins enclosed by the envelope are filled: a stretch of
    desert without observers in the middle of a range is not outside it (the teacher's
    habitat match decides there). Larger enclosed areas stay out, such as the interior
    of a continent ringed by the records of a coastal bird. ``skip_cells`` (boolean per
    cell) leaves the records of those cells out.
    """

    cells = np.repeat(data.row_cell, np.diff(data.ptr))
    col = data.col
    if skip_cells is not None:
        keep = ~skip_cells[cells]
        cells, col = cells[keep], col[keep]
    lat_bin = np.clip((data.cell_lat + 90).astype(int), 0, 179)
    lng_bin = np.clip((data.cell_lng + 180).astype(int), 0, 359)
    occupied = torch.zeros(data.n_species, 180, 360, dtype=torch.bool)
    occupied[torch.from_numpy(col), torch.from_numpy(lat_bin[cells]), torch.from_numpy(lng_bin[cells])] = True
    parts = []
    for i in range(0, data.n_species, 1000):
        x = occupied[i:i + 1000].float()[:, None]
        x = F.pad(x, (radius, radius, 0, 0), mode='circular')  # longitude wraps
        x = F.pad(x, (0, 0, radius, radius))                   # latitude does not
        inside = (F.max_pool2d(x, 2 * radius + 1, stride=1)[:, 0] > 0).numpy()
        parts.append(torch.from_numpy(np.stack([fill_gaps(m, max_gap) for m in inside])))
    return torch.cat(parts)


def season_limits(data: TrainingData, margin: float, min_rows: int = 200, q: float = 0.01,
                  skip_cells: np.ndarray | None = None, min_count: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(north, south)``, each ``[species, 48]``: the latitudes a species' target is limited to in each week.

    The limit is the ``1 - q`` (``q``) quantile of the latitudes of the species' records in the
    week and two weeks on each side, plus (minus) ``margin`` degrees; with ``min_count`` it is
    instead the northernmost (southernmost) one-degree band with at least ``min_count`` such
    records, so single stray records do not set it and thin range edges stay in. It is set only where the
    species has at least ``min_rows`` records in those weeks and the records of its group reach
    beyond it in the same weeks: no limit where observers do not go further. Elsewhere north is
    90 and south -90.
    """
    lat_bin = np.clip((data.cell_lat[data.row_cell] + 90).astype(np.int64), 0, 179)
    week = data.row_week.astype(np.int64) - 1
    key = week * 180 + lat_bin                                   # per row
    use = np.ones(len(key), bool) if skip_cells is None else ~skip_cells[data.row_cell]
    n_s = data.n_species
    per_row = np.diff(data.ptr)
    flat = np.repeat(np.where(use, key, -1).astype(np.int32), per_row)
    keep = flat >= 0
    flat = data.col[keep] * (48 * 180) + flat[keep]
    hist = np.bincount(flat, minlength=n_s * 48 * 180).astype(np.int32).reshape(n_s, 48, 180)
    del flat, keep
    reach = np.bincount(data.row_group[use] * (48 * 180) + key[use],
                        minlength=len(data.groups) * 48 * 180).reshape(len(data.groups), 48, 180)
    window = lambda h: sum(np.roll(h, d, axis=1) for d in (-2, -1, 0, 1, 2))
    hist, reach = window(hist), window(reach)
    north = np.full((n_s, 48), 90.0, np.float32)
    south = np.full((n_s, 48), -90.0, np.float32)
    g_any = reach > 0
    g_top = 179 - np.argmax(g_any[:, :, ::-1], axis=2) - 90 + 1.0   # upper edge of the northernmost bin
    g_bot = np.argmax(g_any, axis=2) - 90.0
    for i in range(0, n_s, 500):
        h = hist[i:i + 500].astype(np.float64)
        total = h.sum(2)
        cum = np.cumsum(h, 2) / np.maximum(total, 1)[..., None]
        if min_count:
            dense = h >= min_count
            hi = 179 - np.argmax(dense[:, :, ::-1], axis=2) - 90 + 1.0 + margin
            lo = np.argmax(dense, axis=2) - 90.0 - margin
            total = np.where(dense.any(2), total, 0)
        else:
            hi = np.argmax(cum >= 1 - q, axis=2) - 90 + 1.0 + margin
            lo = np.argmax(cum > q, axis=2) - 90.0 - margin
        grp = data.species_group[i:i + 500]
        ok = total >= min_rows
        north[i:i + 500] = np.where(ok & (hi < g_top[grp]), hi, 90.0)
        south[i:i + 500] = np.where(ok & (lo > g_bot[grp]), lo, -90.0)
    return torch.from_numpy(north), torch.from_numpy(south)


def sector_absence(data: TrainingData, width: float, height: float = 15.0, min_rows: int = 200,
                   min_group: int = 50, ratio: float = 0.05,
                   skip_cells: np.ndarray | None = None) -> torch.Tensor:
    """``[species, 48, boxes]`` True where a species is seasonally absent from a box of
    ``width`` degrees of longitude and ``height`` degrees of latitude.

    A species counts as absent in a week where it has at least ``min_rows`` rows in the box over
    the year, its group has at least ``min_group`` rows there in the week and two weeks on each
    side, and the species has at most ``ratio`` times the rows it would have at its annual share
    of the group's rows. Summer visitors are absent in winter where observers go but do not
    report them; residents of thinly observed seasons are not. Box index: lat band * columns + column.
    """
    n_lng, n_lat = int(np.ceil(360 / width)), int(np.ceil(180 / height))
    n_box = n_lng * n_lat
    use = np.ones(len(data.row_cell), bool) if skip_cells is None else ~skip_cells[data.row_cell]
    box = box_index(data.cell_lat[data.row_cell], data.cell_lng[data.row_cell], width, height)
    key = (data.row_week.astype(np.int64) - 1) * n_box + box
    flat = np.repeat(np.where(use, key, -1), np.diff(data.ptr))
    keep = flat >= 0
    n_s = data.n_species
    cnt = np.bincount(data.col[keep].astype(np.int64) * (48 * n_box) + flat[keep],
                      minlength=n_s * 48 * n_box).reshape(n_s, 48, n_box)
    del flat, keep
    grp_rows = np.bincount(data.row_group[use] * (48 * n_box) + key[use],
                           minlength=len(data.groups) * 48 * n_box).reshape(len(data.groups), 48, n_box)
    window = lambda h: sum(np.roll(h, d, axis=1) for d in (-2, -1, 0, 1, 2))
    year, cnt_w = cnt.sum(1), window(cnt)
    g = grp_rows[data.species_group]                               # [species, 48, boxes]
    g_w, g_year = window(g), g.sum(1)
    expected = year[:, None, :] * g_w / np.maximum(g_year, 1)[:, None, :]
    seen = g_w >= min_group
    absent = (year >= min_rows)[:, None, :] & seen & (cnt_w <= ratio * expected)
    # a box without observers in the week takes the verdict of its latitude band: absent if the species
    # is absent from every observed box of the band where it is regular, has records in the box, and
    # has no rows there in the window
    band = lambda x: x.reshape(n_s, 48, n_lat, n_lng)
    regular = band(((year >= min_rows)[:, None, :] & seen))
    band_absent = (band(absent).sum(3) == regular.sum(3)) & (regular.sum(3) > 0)   # [species, 48, n_lat]
    fill = band(~seen & (year >= min_rows // 10)[:, None, :] & (cnt_w == 0)) & band_absent[..., None]
    return torch.from_numpy(absent | fill.reshape(n_s, 48, n_box))


def box_index(lat, lng, width: float, height: float = 15.0):
    """Box of ``sector_absence`` for each coordinate (numpy arrays or torch tensors)."""
    n_lng, n_lat = int(np.ceil(360 / width)), int(np.ceil(180 / height))
    if isinstance(lat, torch.Tensor):
        return (torch.clamp(((lat + 90) // height).long(), 0, n_lat - 1) * n_lng
                + torch.clamp(((lng + 180) // width).long(), 0, n_lng - 1))
    return (np.clip(((lat + 90) // height).astype(np.int64), 0, n_lat - 1) * n_lng
            + np.clip(((lng + 180) // width).astype(np.int64), 0, n_lng - 1))


def effort_free(data: TrainingData, skip_cells: np.ndarray | None = None) -> torch.Tensor:
    """``[48, 180, 360]`` True where no row of any group lies in the one-degree bin or its eight
    neighbours in the week or two weeks on each side."""
    use = np.ones(len(data.row_cell), bool) if skip_cells is None else ~skip_cells[data.row_cell]
    cells = data.row_cell[use]
    lat_bin = np.clip((data.cell_lat[cells] + 90).astype(np.int64), 0, 179)
    lng_bin = np.clip((data.cell_lng[cells] + 180).astype(np.int64), 0, 359)
    rows = np.bincount((data.row_week[use].astype(np.int64) - 1) * 64800 + lat_bin * 360 + lng_bin,
                       minlength=48 * 64800).reshape(48, 180, 360)
    rows = sum(np.roll(rows, k, 0) for k in (-2, -1, 0, 1, 2))
    rows = np.pad(rows, ((0, 0), (1, 1), (0, 0)))  # latitude does not wrap, longitude does
    rows = sum(np.roll(np.roll(rows, a, 1), b, 2) for a in (-1, 0, 1) for b in (-1, 0, 1))[:, 1:-1]
    return torch.from_numpy(rows == 0)


def fill_gaps(inside: np.ndarray, max_gap: int) -> np.ndarray:
    """``inside`` with every enclosed area of at most ``max_gap`` cells set (areas at the grid edge stay out)."""
    from scipy.ndimage import label

    gaps, n = label(~inside)
    if n == 0:
        return inside
    small = np.bincount(gaps.ravel(), minlength=n + 1) <= max_gap
    small[0] = False
    small[np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))] = False
    return inside | small[gaps]


def rate_of_score(score: torch.Tensor, curve: dict = DEFAULT_CURVE) -> torch.Tensor:
    """Encounter rate that the score curve maps to ``score`` (floors are set as scores)."""
    gain, offset = curve_terms(curve)
    return torch.exp((torch.logit(score) - offset) / gain)


def floor_targets(population_path: str, cells_hex: list[str], rows: list[dict]) -> np.ndarray:
    """Floor score of each listed species (columns) in each pool cell, from its profile (``training.ubiquitous``)."""
    import pandas as pd

    table = pd.read_parquet(population_path)
    index = {h: i for i, h in enumerate(table.h3)}
    values = table[['pop_density', 'built']].to_numpy(np.float32)
    out = np.zeros((len(cells_hex), 2), np.float32)
    rows_ = np.array([index.get(h, -1) for h in cells_hex])
    out[rows_ >= 0] = values[rows_[rows_ >= 0]]
    return profile_scores(rows, out[:, 0], out[:, 1])


def main(argv=None) -> None:
    import h3
    import pandas as pd

    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start = time.time()

    data = TrainingData(args.data)
    teacher = load_checkpoint(args.teacher, data_file=args.data)
    if teacher.kind != 'teacher' or teacher.species != data.species:
        raise SystemExit('the teacher must be a habitat teacher trained on this training file')
    teachers = [(teacher.model.to(device), teacher.env.to(device))]
    for path in [args.teacher] + args.more_teachers:
        other = teacher if path == args.teacher else load_checkpoint(path, data_file=args.data)
        if other.kind != 'teacher' or other.species != data.species:
            raise SystemExit(f'{path}: the teacher must be a habitat teacher trained on this training file')
        if not (np.allclose(other.feature_mean, teacher.feature_mean) and np.allclose(other.feature_std, teacher.feature_std)):
            raise SystemExit(f'{path}: habitat features scaled differently from the first teacher')
        teacher_holdout = float((other.extra.get('args') or {}).get('holdout_km') or 0.0)
        if teacher_holdout != args.holdout_km:
            raise SystemExit(f'--holdout-km {args.holdout_km:g} differs from the teacher\'s ({teacher_holdout:g} km); '
                             'a spatial test needs both held out the same way')
        if other is not teacher:
            teachers.append((other.model.to(device), other.env.to(device)))
    if len(teachers) > 1:
        print(f'{len(teachers)} teachers: targets are their mean rate', flush=True)
    skip = None
    if args.holdout_km > 0:
        # As in train_teacher.py: records near benchmark cells shape neither the envelope
        # nor the list of marine species (the teacher should be held out the same way).
        if not args.benchmark:
            raise SystemExit('--holdout-km needs --benchmark')
        from evaluation.benchmark import read_benchmark
        bench_cells, _ = read_benchmark(args.benchmark)
        skip = data.cells_near(bench_cells.lat.to_numpy(), bench_cells.lng.to_numpy(), args.holdout_km)
        print(f'{int(skip.sum())} cells within {args.holdout_km:.0f} km of a benchmark cell left out', flush=True)

    # Pool: land cells of the habitat table, then the cells of the training file.
    habitat = pd.read_parquet(args.habitat)
    habitat = habitat[habitat.bio01.notna()]
    names = [c for c in habitat.columns if c not in ('h3', 'n_px')]
    pool_hex = list(habitat.h3) + [h3.latlng_to_cell(float(a), float(b), 5) for a, b in zip(data.cell_lat, data.cell_lng)]
    land = np.concatenate([np.ones((len(habitat), 1), np.float32), np.nan_to_num(habitat[names].to_numpy(np.float32))], 1)
    raw = np.concatenate([land, np.load(args.data, allow_pickle=False)['cell_feat']])
    features = np.clip((raw - teacher.feature_mean) / teacher.feature_std, -6, 6).astype(np.float32)
    centers = np.array([h3.cell_to_latlng(h) for h in habitat.h3], np.float32)
    lat_all = np.concatenate([centers[:, 0], data.cell_lat])
    lng_all = np.concatenate([centers[:, 1], data.cell_lng])

    marine = sea = inland = None
    if args.ocean:
        # Open-ocean cells, Antarctic land and Arctic ice caps join the pool (no habitat data
        # there); only marine species keep their rates at sea and on the ice near the sea,
        # and nothing does farther inland on the ice.
        sea_lat, sea_lng = ocean_cells()
        ice_lat, ice_lng = antarctic_cells()
        cap_lat, cap_lng = ice_cap_cells(set(habitat.h3))
        ice_lat, ice_lng = np.concatenate([ice_lat, cap_lat]), np.concatenate([ice_lng, cap_lng])
        sea_lat, sea_lng = np.concatenate([sea_lat, ice_lat]), np.concatenate([sea_lng, ice_lng])
        no_data = np.clip((np.zeros((len(sea_lat), raw.shape[1]), np.float32) - teacher.feature_mean)
                          / teacher.feature_std, -6, 6).astype(np.float32)
        features = np.concatenate([features, no_data])
        pool_hex += [h3.latlng_to_cell(float(a), float(b), 5) for a, b in zip(sea_lat, sea_lng)]
        lat_all, lng_all = np.concatenate([lat_all, sea_lat]), np.concatenate([lng_all, sea_lng])
        has_habitat = np.concatenate([np.ones(len(habitat), bool), data.cell_has_habitat, np.zeros(len(sea_lat), bool)])
        ice_share = np.zeros(len(lat_all), np.float32)
        if 'lc_15' in names:  # permanent snow and ice
            ice_share[:len(raw)] = raw[:, 1 + names.index('lc_15')]
        ice, far = ice_mask(lat_all, lng_all, has_habitat, ice_share)
        sea = torch.from_numpy(((open_ocean(lat_all, lng_all) | (lat_all < ANTARCTIC)) & ~has_habitat) | ice).to(device)
        inland = torch.from_numpy(far).to(device)
        marine = torch.from_numpy(marine_species(data, skip_cells=skip)).to(device)
        print(f'ocean: {len(sea_lat) - len(ice_lat)} open-ocean, {len(ice_lat) - len(cap_lat)} Antarctic and '
              f'{len(cap_lat)} ice-cap cells added, {int(sea.sum())} pool cells at sea or on ice, {int(far.sum())} of them '
              f'inland ice, {int(marine.sum())} marine species', flush=True)
    ring = pelagic = None
    if args.pool_km:
        # pool index of the cell under each of 6 points pool_km around every pool cell (itself where none)
        first = {}
        for k, h in enumerate(pool_hex):
            first.setdefault(h, k)
        angle = np.arange(6) * np.pi / 3
        deg = args.pool_km / 111.2
        la = np.clip(lat_all[:, None] + deg * np.sin(angle), -89.9, 89.9).astype(np.float32)
        ln = ((lng_all[:, None] + deg * np.cos(angle) / np.maximum(np.cos(np.radians(lat_all)), 0.05)[:, None]
               + 180) % 360 - 180).astype(np.float32)
        ring = np.array([[first.get(h3.latlng_to_cell(float(x), float(y), 5), -1) for x, y in zip(la[k], ln[k])]
                         for k in range(len(lat_all))], np.int64)
        self_idx = np.broadcast_to(np.arange(len(ring))[:, None], ring.shape)
        # A point outside the land and training cells (open sea, mostly) is the cell itself, and so is a
        # point at sea or on ice next to a land cell: pelagic species stay offshore.
        off = ring < 0
        if sea is not None:
            at_sea = sea.cpu().numpy()
            off |= at_sea[np.where(off, self_idx, ring)] & ~at_sea[:, None]
        if args.pool_elev:
            if 'elev' not in names:
                raise SystemExit('--pool-elev needs an elev column in the habitat table')
            # in mountains, a point far above or below the cell is the cell itself: no highland species in the valley
            elev = np.zeros(len(lat_all), np.float32)
            elev[:len(raw)] = raw[:, 1 + names.index('elev')]
            off |= np.abs(elev[np.where(off, self_idx, ring)] - elev[:, None]) > args.pool_elev
        ring[off] = self_idx[off]
        la[off] = np.broadcast_to(lat_all[:, None], la.shape)[off]
        ln[off] = np.broadcast_to(lng_all[:, None], ln.shape)[off]
        ring_lat, ring_lng = torch.from_numpy(la).to(device), torch.from_numpy(ln).to(device)
        print(f'pool {args.pool_km:g} km: {(ring != self_idx).mean() * 100:.1f} % of the points fall in another '
              f'pool cell, {off.mean() * 100:.1f} % outside land or at sea replaced by the cell', flush=True)
        if args.pool_pelagic < 1:
            pelagic = sea_share(data, skip_cells=skip) >= args.pool_pelagic
            print(f'pool: {int(pelagic.sum())} species with >= {args.pool_pelagic:g} of their rows at sea learn from '
                  f'the cell only', flush=True)
            pelagic = torch.from_numpy(pelagic).to(device)
        ring = torch.from_numpy(ring).to(device)
    pool_lat = torch.from_numpy(lat_all).to(device)
    pool_lng = torch.from_numpy(lng_all).to(device)
    pool_feat = torch.from_numpy(features).to(device)
    n_pool = len(pool_lat)
    pool_cdf = None
    if args.focus:
        # Mix uniform sampling with sampling by observation effort (lists per training cell, to
        # --focus-power); the land habitat cells come first in the pool, then the training cells.
        lists = np.bincount(data.row_cell, weights=data.row_n.astype(np.float64), minlength=len(data.cell_lat))
        effort = np.zeros(n_pool)
        effort[len(habitat):len(habitat) + len(lists)] = lists ** args.focus_power
        p = (1 - args.focus) / n_pool + args.focus * effort / effort.sum()
        pool_cdf = np.cumsum(p)
        pool_cdf /= pool_cdf[-1]
        top = np.sort(p)[::-1]
        print(f'focus {args.focus:g} (power {args.focus_power:g}): the 3 % most sampled pool cells get '
              f'{top[:int(0.03 * n_pool)].sum() * 100:.1f} % of samples', flush=True)

    lat_bin = torch.clamp((pool_lat + 90).long(), 0, 179)
    lng_bin = torch.clamp((pool_lng + 180).long(), 0, 359)
    envelope = None
    if args.envelope:
        envelope = envelope_mask(data, args.envelope, skip).to(device)
        print(f'envelope {args.envelope}°: {envelope.float().mean().item() * 100:.1f} % of (species, bin) inside', flush=True)

    north = south = dark = absent = None
    if args.season_envelope:
        north, south = season_limits(data, args.season_envelope, skip_cells=skip, min_count=args.season_min_count)
        north, south = north.to(device), south.to(device)
        limited = (north < 90) | (south > -90)
        print(f'season envelope {args.season_envelope:g}°: {limited.float().mean().item() * 100:.1f} % of '
              f'(species, week) limited, {int(limited.any(1).sum())} species', flush=True)
        if args.season_dark:
            dark = effort_free(data, skip).to(device)
            share = dark[:, lat_bin, lng_bin].float().mean().item()
            print(f'season envelope only without records nearby: {share * 100:.1f} % of (pool cell, week)', flush=True)
        if args.season_sectors:
            absent = sector_absence(data, args.season_sectors, skip_cells=skip).to(device)
            sector = box_index(pool_lat, pool_lng, args.season_sectors)
            print(f'season boxes {args.season_sectors:g}° x 15°: {absent.float().mean().item() * 100:.2f} % of '
                  f'(species, week, box) absent, {int(absent.any(2).any(1).sum())} species', flush=True)

    species, codes = list(data.species), list(data.codes)
    floor_cols, floor_rates = [], None
    if args.ubiquitous:
        listed = load_ubiquitous(args.ubiquitous)
        for r in listed:
            if r['birdnet_id'] not in species:  # always an output, even without records
                species.append(r['birdnet_id'])
                codes.append('')
        index = {b: i for i, b in enumerate(species)}
        floor_cols = [index[r['birdnet_id']] for r in listed]
        if not args.population:
            raise SystemExit('--ubiquitous needs --population')
        floor_rates = rate_of_score(torch.from_numpy(floor_targets(args.population, pool_hex, listed)).to(device))
        print('always in:', ', '.join(f"{r['name']} ({r['kind']})" for r in listed), flush=True)
    n_extra = len(species) - data.n_species

    student = create_model(
        n_species=len(species), n_env_features=1, model_scale=args.scale, coord_harmonics=args.harmonics,
        week_harmonics=args.week_harmonics, species_bottleneck=args.bottleneck, film_dim=args.film,
        encoder_blocks=args.encoder_blocks, species_head_blocks=args.head_blocks).to(device)
    # most species are absent from most places: start the output near rate 0.0025
    nn.init.constant_([m for m in student.species_head.modules() if isinstance(m, nn.Linear)][-1].bias, -6.0)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=min(0.3, max(0.05, 2 / args.steps)))
    n_params = sum(p.numel() for n, p in student.named_parameters() if not n.startswith('env_head'))
    print(f'pool {n_pool} cells; student {n_params / 1e6:.2f} M parameters (about {n_params / 1e6:.1f} MB as INT8)', flush=True)

    score_gain, score_offset = curve_terms(DEFAULT_CURVE, per_species=False)
    del data, habitat, land, raw, features  # the training rows are only needed to build the masks
    gc.collect()
    student.train()
    running = 0.0
    ema = None
    for step in range(1, args.steps + 1):
        if pool_cdf is None:
            i = torch.from_numpy(rng.integers(0, n_pool, args.batch_size)).to(device)
        else:
            i = torch.from_numpy(np.minimum(np.searchsorted(pool_cdf, rng.random(args.batch_size)), n_pool - 1)).to(device)
        week = torch.from_numpy(rng.integers(1, 49, args.batch_size).astype(np.float32)).to(device)
        with torch.no_grad():
            t_lat, t_lng, t_feat = pool_lat[i], pool_lng[i], pool_feat[i]
            if ring is not None:
                # one of the 7 points per sample: BCE is linear in the target, so the expected loss
                # is that of the 7-point mean at the cost of one teacher pass
                a = torch.from_numpy(rng.integers(0, 7, args.batch_size)).to(device)
                away = a > 0
                k = (a - 1).clamp_min(0)
                t_lat = torch.where(away, ring_lat[i, k], t_lat)
                t_lng = torch.where(away, ring_lng[i, k], t_lng)
                t_feat = torch.where(away[:, None], pool_feat[ring[i, k]], t_feat)
            target = sum(torch.sigmoid(net.species_head(net.encoder(t_lat, t_lng, week)
                                                        + habitat_embedding(env, t_feat, week)))
                         for net, env in teachers) / len(teachers)
            if envelope is not None:
                target = target * envelope[:, lat_bin[i], lng_bin[i]].T
            if north is not None:
                w = week.long() - 1
                la = pool_lat[i][:, None]
                inside = (la <= north[:, w].T) & (la >= south[:, w].T)
                if absent is not None:
                    inside = inside & ~absent[:, w, sector[i]].T
                if dark is not None:
                    inside = inside | ~dark[w, lat_bin[i], lng_bin[i]][:, None]
                target = target * inside
            if sea is not None:
                target = torch.where(sea[i][:, None] & ~marine[None], torch.zeros_like(target), target)
                target = torch.where(inland[i][:, None], torch.zeros_like(target), target)
            if n_extra:
                target = torch.cat([target, torch.zeros(len(target), n_extra, device=device)], 1)
            if floor_cols:
                target[:, floor_cols] = torch.maximum(target[:, floor_cols], floor_rates[i])
            weight = None
            if pelagic is not None:
                # pelagic species learn from the cell only: weight 7 there, 0 at the 6 points around it
                weight = torch.where(pelagic[None], torch.where(away[:, None], 0.0, 7.0), 1.0)
                if n_extra:
                    weight = torch.cat([weight, torch.ones(len(weight), n_extra, device=device)], 1)
        out = student(pool_lat[i], pool_lng[i], week, return_env=False)
        bce = F.binary_cross_entropy_with_logits(out['species_logits'], target, reduction='none')
        loss = (bce if weight is None else bce * weight).sum(1).mean()
        if args.score_weight:
            # logit(score) = offset + gain * ln(rate); BCE on rates hardly sees 0.1 % vs 0.5 %, the scores do
            score_logit = score_offset + score_gain * F.logsigmoid(out['species_logits'])
            target_score = torch.sigmoid(score_offset + score_gain * torch.log(target.clamp_min(1e-8)))
            bce = F.binary_cross_entropy_with_logits(score_logit, target_score, reduction='none')
            loss = loss + args.score_weight * (bce if weight is None else bce * weight).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()
        sched.step()
        if args.ema and step > args.steps // 2:
            weights = [v for v in student.state_dict().values() if v.is_floating_point()]
            if ema is None:
                ema = [v.detach().clone() for v in weights]
            else:
                torch._foreach_lerp_(ema, weights, 1 - args.ema)
        running += loss.item()
        if step % 500 == 0:
            print(f'step {step:7d}  loss {running / 500:8.3f}  {(time.time() - start) / 60:5.1f} min', flush=True)
            running = 0.0

    save_and_score(args, args.tag, student.state_dict(), species, codes, n_params)
    if ema is not None:
        state = student.state_dict()
        for k, v in zip([k for k, v in state.items() if v.is_floating_point()], ema):
            state[k] = v
        save_and_score(args, f'{args.tag}_ema', state, species, codes, n_params)
    print(f'done in {(time.time() - start) / 60:.1f} min')


def save_and_score(args, tag: str, state: dict, species: list, codes: list, n_params: int) -> None:
    path = f'{args.out}/{tag}.pt'
    torch.save(dict(state=state, species=species, codes=codes, args=vars(args)), path)
    result = dict(args=vars(args), params=n_params)
    if args.benchmark:
        from evaluation.benchmark import evaluate
        predictor = load_checkpoint(path)
        result['benchmark'] = evaluate(predictor, args.benchmark)
        print(('' if tag == args.tag else tag + ' ') + 'FP32', json.dumps(result['benchmark']['geoscore']), flush=True)
        if args.int8_check:
            quantize_weights(predictor.model)
            result['benchmark_int8'] = evaluate(predictor, args.benchmark)
            print(('' if tag == args.tag else tag + ' ') + 'INT8', json.dumps(result['benchmark_int8']['geoscore']), flush=True)
    with open(f'{args.out}/{tag}.json', 'w') as f:
        json.dump(result, f, indent=1)
    if args.results and 'benchmark' in result:
        line = dict(tag=tag, params_m=round(n_params / 1e6, 2), **result['benchmark']['geoscore'])
        if 'benchmark_int8' in result:
            line.update({f'int8_{k}': v for k, v in result['benchmark_int8']['geoscore'].items()})
        with open(args.results, 'a') as f:
            f.write(json.dumps(line) + '\n')


if __name__ == '__main__':
    main()
