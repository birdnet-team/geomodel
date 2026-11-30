"""Humans and domestic animals: species that are always in the model (``data/ubiquitous.csv``).

Each row gives a score profile over population density:

* ``floor``: score on empty land; the release keeps it as a constant floor.
* ``top``: score where the species reaches its full level; for domestic animals it is also
  the release cap, so they pass everywhere without topping a list.
* ``full_at``: people per km² at which ``top`` is reached (log scale from 0). 20 % built-up
  area counts as full as well.
* ``city_loss``: score lost from 1,000 to 10,000 people per km² (livestock is scarce in
  dense cities).

Different profiles keep the species apart: in a town each sits at its own level instead
of all of them at the same cap.
"""

from __future__ import annotations

import csv

import numpy as np

KINDS = ('human', 'domestic')


def load_ubiquitous(path: str) -> list[dict]:
    """Rows of the file with the profile values as floats."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['kind'] not in KINDS:
                raise SystemExit(f"{path}: kind must be one of {KINDS}, got {r['kind']!r} ({r['name']})")
            p = dict(r, **{k: float(r[k]) for k in ('floor', 'top', 'full_at', 'city_loss')})
            if not 0 < p['floor'] <= p['top'] < 1:
                raise SystemExit(f"{path}: {r['name']}: need 0 < floor <= top < 1")
            rows.append(p)
    return rows


def profile_scores(rows: list[dict], pop_density: np.ndarray, built: np.ndarray) -> np.ndarray:
    """Score of each row's species (columns) in each cell (rows), from people per km² and built-up share."""
    lp = np.log10(1 + np.asarray(pop_density, np.float64))[:, None]
    urban = np.clip(np.asarray(built, np.float64) * 5, 0, 1)[:, None]
    floor, top, full_at, loss = (np.array([r[k] for r in rows])[None] for k in ('floor', 'top', 'full_at', 'city_loss'))
    level = np.maximum(np.clip(lp / np.log10(1 + full_at), 0, 1), urban)
    city = np.clip(lp - 3, 0, 1)
    return (floor + (top - floor) * level - loss * city).astype(np.float32)
