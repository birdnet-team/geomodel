import numpy as np
import torch

from distill import box_index, effort_free, envelope_mask, fill_gaps, quantize_weights, season_limits, sector_absence
from model.model import create_model
from training.data import HELD_OUT, TRAIN, VALIDATION, TrainingData
from training.ocean import antarctic_cells, ice_cap_cells, ice_mask, marine_species, near_sea, open_ocean, sea_share
from training.ubiquitous import load_ubiquitous, profile_scores


def test_training_data_batch(tiny_training_file):
    data = TrainingData(str(tiny_training_file))
    rows = data.rows(TRAIN)
    assert len(rows) == 5
    b = data.batch(rows, torch.device('cpu'))
    assert b['target'].shape == (5, 5)
    assert torch.isclose(b['target'][0, 0], torch.tensor(0.5))
    # a bird row masks the two non-bird species and vice versa
    assert b['mask'][0].tolist() == [1, 1, 1, 0, 0]
    assert b['mask'][3].tolist() == [0, 0, 0, 1, 1]
    assert b['features'].shape == (5, 4)


def test_validation_blocks_can_join_training(tiny_training_file):
    data = TrainingData(str(tiny_training_file))
    data.row_split[:2] = VALIDATION
    data.merge_validation_into_train()
    assert not (data.row_split == VALIDATION).any() and (data.row_split[:2] == TRAIN).all()


def test_hold_out_near(tiny_training_file):
    data = TrainingData(str(tiny_training_file))
    n = data.hold_out_near(np.array([50.9]), np.array([13.0]), km=50)
    assert n == 2
    assert (data.row_split[data.row_cell <= 1] == HELD_OUT).all()


def test_envelope_mask_radius_and_wrap(tiny_training_file):
    data = TrainingData(str(tiny_training_file))
    env = envelope_mask(data, radius=2)
    lat_bin, lng_bin = int(50.8 + 90), int(12.9 + 180)  # records at 50.8 and 51.0 N (bins 140, 141)
    assert env[0, lat_bin, lng_bin] and env[0, lat_bin + 3, lng_bin - 1]  # 2 bins from (141, 193)
    assert not env[0, lat_bin + 4, lng_bin] and not env[0, lat_bin - 3, lng_bin]
    assert not env[0].any(dim=0)[0:150].any()  # nothing far west
    # species 2 is near 151.2 E; the envelope must not leak across unrelated longitudes
    assert env[2, int(-33.9 + 90), int(151.2 + 180)]


def test_envelope_leaves_out_held_out_cells(tiny_training_file):
    data = TrainingData(str(tiny_training_file))
    skip = data.cells_near(np.array([50.9]), np.array([13.0]), km=50)  # the two cells near Chemnitz
    assert skip.tolist() == [True, True, False, False]
    env = envelope_mask(data, radius=2, skip_cells=skip)
    assert not env[0].any() and not env[1].any()  # recorded only near the benchmark point
    assert env[2, int(-33.9 + 90), int(151.2 + 180)]


def test_season_limits():
    from types import SimpleNamespace
    # species 0 at 50.5 N in weeks 20-24 and at 70.5 N in week 2; species 1 (resident) at 70.5 N all
    # year; bird records reach 70.5 N in every week, so species 0's summer limit is set, its winter one not
    cells = np.array([50.5, 70.5, -20.5], np.float32)
    rows, cols = [], []
    for w in range(1, 49):
        rows.append((1, w)); cols.append([1])
    for w in range(20, 25):
        rows.append((0, w)); cols.append([0])
    cols[rows.index((1, 2))].append(0)                 # species 0 also at 70.5 N in week 2
    rows.append((2, 22)); cols.append([1])   # southern record of the resident in week 22
    ptr = np.cumsum([0] + [len(c) for c in cols])
    d = SimpleNamespace(ptr=ptr, col=np.array([c for cc in cols for c in cc], np.int64),
                        row_cell=np.array([r[0] for r in rows]), row_week=np.array([r[1] for r in rows], np.float32),
                        row_group=np.zeros(len(rows), np.int64), cell_lat=cells, n_species=2, groups=['Aves'],
                        species_group=np.zeros(2, np.int64))
    north, south = season_limits(d, margin=1, min_rows=1)
    assert north[0, 21] == 52 and south[0, 21] == 49     # bins 140 (50-51 N), +-1 degree
    assert north[0, 1] == 90                              # week 2: its record is the northernmost
    assert north[0, 35] == 90                             # no records in weeks 34-38: no limit
    assert north[1, 21] == 90 and south[1, 21] == -90     # the resident's records are the group's extremes
    # with a count threshold: week 22 sees all five summer records (weeks 20-24), week 21 only four
    north, _ = season_limits(d, margin=1, min_rows=1, min_count=5)
    assert north[0, 21] == 52 and north[0, 20] == 90

    d.cell_lng = np.array([179.5, 10.5, 10.5], np.float32)
    dark = effort_free(d).numpy()
    assert not dark[21, 140, 359] and not dark[21, 141, 0]  # the bin of 50.5 N 179.5 E and its neighbour across 180
    assert dark[21, 120, 359] and dark[21, 142, 357]        # 30.5 N; two bins away
    assert not dark[0, 160, 190] and dark[10, 140, 359]      # resident all year; summer records only in weeks 20-24


def test_sector_absence():
    from types import SimpleNamespace
    # three boxes in the 60-75 N band: A (10 E) and B (40 E) observed all year, C (100 E) observed in summer only.
    # Species 0 is a summer visitor (weeks 20-30) in all three; species 1 is resident in A and B.
    cells = np.array([62.5, 62.5, 62.5], np.float32)
    lngs = np.array([10.5, 40.5, 100.5], np.float32)
    rows, cols = [], []
    for c in (0, 1):
        for w in range(1, 49):
            for _ in range(3):
                rows.append((c, w)); cols.append([1] + ([0] if 20 <= w <= 30 else []))
    for w in range(20, 31):
        rows.append((2, w)); cols.append([0])
    ptr = np.cumsum([0] + [len(c) for c in cols])
    d = SimpleNamespace(ptr=ptr, col=np.array([c for cc in cols for c in cc], np.int64),
                        row_cell=np.array([r[0] for r in rows]), row_week=np.array([r[1] for r in rows], np.float32),
                        row_group=np.zeros(len(rows), np.int64), cell_lat=cells, cell_lng=lngs, n_species=2,
                        groups=['Aves'], species_group=np.zeros(2, np.int64))
    a = sector_absence(d, 30, min_rows=10, min_group=5).numpy()
    A, B, C = box_index(cells, lngs, 30)
    assert a[0, 1, A] and a[0, 1, B] and not a[0, 24, A]   # summer visitor: absent in winter, present in summer
    assert not a[1, :, A].any()                            # resident never absent
    assert a[0, 1, C]                                      # unobserved in winter: takes the band's verdict
    assert not a[0, 24, C]


def test_open_ocean_and_marine_species(tiny_training_file):
    assert open_ocean([0.0, 50.83], [-150.0, 12.92]).tolist() == [True, False]
    data = TrainingData(str(tiny_training_file))
    assert not marine_species(data, min_rows=1).any()  # nothing recorded at sea


def test_marine_species_found_at_sea(tiny_training_file, tmp_path):
    z = dict(np.load(tiny_training_file))
    # the last row (the open-sea cell) now records species 2
    z['col'] = np.append(z['col'], np.int32(2))
    z['val'] = np.append(z['val'], np.float32(0.2))
    z['ptr'] = z['ptr'].copy()
    z['ptr'][-1] += 1
    path = tmp_path / 'sea.npz'
    np.savez(path, **z)
    data = TrainingData(str(path))
    assert marine_species(data, min_rows=1).tolist() == [False, False, True, False, False]
    assert not marine_species(data, min_rows=1, skip_cells=np.array([False, False, False, True])).any()
    assert sea_share(data).tolist() == [0.0, 0.0, 0.5, 0.0, 0.0]  # species 2: one row on land, one at sea
    assert not sea_share(data, skip_cells=np.array([False, False, False, True])).any()


def test_weight_rounding_matches_int8_grid():
    torch.manual_seed(0)
    model = create_model(n_species=50, n_env_features=1, model_scale=0.25, coord_harmonics=4, week_harmonics=4)
    quantize_weights(model)
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and not name.startswith('env_head') and m.weight.numel() >= 4096:
            if not m.weight.any():  # zero-initialized layers stay zero
                continue
            scale = m.weight.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
            steps = m.weight / scale
            assert torch.allclose(steps, steps.round(), atol=1e-3)


def test_small_islands_are_not_open_ocean():
    # Cape Verde (Santo Antão), Attu, Great Barrier Island: land within a few km of the point
    assert not open_ocean([16.59, 52.39, -36.24], [-24.24, 173.58, 175.51]).any()


def test_antarctic_cells_cover_the_ice_and_not_the_sea():
    lat, lng = antarctic_cells(res=2)
    assert len(lat) and lat.max() < -60
    assert lat.min() < -85  # reaches the pole
    near = lat < -89
    assert len(np.unique(np.floor(lng[near] / 30))) == 12  # dense on the circles around the pole
    assert not open_ocean(lat, lng).any()


def test_student_with_env_head_loads(tmp_path):
    from model.io import load

    model = create_model(n_species=3, n_env_features=7, model_scale=0.25, coord_harmonics=4)
    args = dict(scale=0.25, harmonics=4, week_harmonics=8, bottleneck=None, film=None)
    torch.save(dict(state=model.state_dict(), species=['a', 'b', 'c'], codes=['', '', ''], args=args), tmp_path / 's.pt')
    p = load(str(tmp_path / 's.pt'))
    assert p.rates([10.0], [20.0], [5]).shape == (1, 3)


def test_held_out_years_alignment(tiny_training_file):
    """Past file and model list the species in other orders; an oracle model and the past lookup
    must still score perfectly, and prevalence must be the effort-weighted mean rate."""
    from evaluation.held_out_years import evaluate

    test = dict(np.load(tiny_training_file, allow_pickle=False))
    perm = np.array([3, 0, 4, 2, 1])  # past species i is test species perm[i]
    inverse = np.argsort(perm)
    past = dict(test, species=test['species'][perm], species_grp=test['species_grp'][perm],
                codes=test['codes'][perm], col=inverse[test['col']].astype(np.int32))
    species = [str(s) for s in test['species']]

    class Oracle:  # returns each test row's rates, in reversed species order
        def __init__(self):
            self.species = species[::-1]

        def rates(self, lat, lng, week, features=None):
            out = np.zeros((len(lat), len(species)), np.float32)
            for i, (la, lo, w) in enumerate(zip(lat, lng, week)):
                for r in range(len(test['row_cell'])):
                    c = test['row_cell'][r]
                    if test['cell_lat'][c] == la and test['cell_lng'][c] == lo and test['row_week'][r] == w:
                        out[i, test['col'][test['ptr'][r]:test['ptr'][r + 1]]] = test['val'][test['ptr'][r]:test['ptr'][r + 1]]
            return out[:, ::-1]

    report = evaluate(test, past, {'oracle': Oracle()}, min_n=1.0)
    for name in ('oracle', 'past'):
        assert report[f'Aves/{name}']['top10'] == 1.0 and report[f'Aves/{name}']['recall_regular'] == 1.0
    assert report['Aves/past']['past_rows_found'] == 1.0
    # prevalence over the Aves rows (n_w 40, 10, 30, 2): effort-weighted mean rate per species
    prev = np.array([0.5 * 40 + 0.3 * 10, 0.1 * 40, 0.8 * 30]) / 82
    targets = np.array([[0.5, 0.1, 0], [0.3, 0, 0], [0, 0, 0.8], [0, 0, 0]])
    loss = -(targets * np.log(prev) + (1 - targets) * np.log1p(-prev)).sum(1).mean()
    assert np.isclose(report['Aves/prevalence']['logloss'], loss, atol=1e-3)


def test_held_out_years_past_lookup(tiny_training_file):
    """With the same file as past and test, the past lookup reproduces the targets."""
    from evaluation.held_out_years import evaluate

    z = dict(np.load(tiny_training_file, allow_pickle=False))

    class Constant:
        species = [str(s) for s in z['species']]

        def rates(self, lat, lng, week, features=None):
            return np.full((len(lat), len(self.species)), 0.1, np.float32)

    report = evaluate(z, z, {'flat': Constant()}, min_n=1.0)
    assert report['Aves/past']['past_rows_found'] == 1.0
    assert report['Aves/past']['top10'] == 1.0 and report['Aves/past']['recall_regular'] == 1.0
    assert report['Aves/past']['logloss'] < report['Aves/flat']['logloss']
    assert set(report) >= {'Aves/flat', 'Aves/prevalence', 'Other/past'}


def test_fill_gaps_fills_small_enclosed_areas_only():
    inside = np.zeros((20, 40), bool)
    inside[2:9, 2:9] = True
    inside[4:6, 4:6] = False      # small gap inside the range
    inside[2:18, 15:35] = True
    inside[4:16, 17:33] = False   # large enclosed area (12 x 16)
    out = fill_gaps(inside, max_gap=100)
    assert out[4:6, 4:6].all()
    assert not out[4:16, 17:33].any()
    assert not out[0].any()       # outside the range stays out


def test_ubiquitous_profiles():
    rows = load_ubiquitous('data/ubiquitous.csv')
    names = [r['name'] for r in rows]
    pop = np.array([0, 30, 300, 10000.])
    s = profile_scores(rows, pop, np.zeros(4))
    assert np.allclose(s[0], [r['floor'] for r in rows])  # empty land: the release floor
    assert (s <= np.array([r['top'] for r in rows]) + 1e-6).all()  # never above the cap
    dom = [i for i, r in enumerate(rows) if r['kind'] == 'domestic']
    assert len(np.unique(np.round(s[2, dom], 3))) == len(dom)  # a town: every domestic species at its own level
    assert s[2, names.index('Human')] == np.float32(0.5)
    cattle = names.index('Domestic Cattle')
    assert s[3, cattle] < s[1, cattle]  # livestock thins out in dense cities
    assert profile_scores(rows, np.zeros(1), np.array([0.2]))[0, names.index('Domestic Dog')] == np.float32(0.5)


def test_ice_caps_and_inland_ice():
    # Greenland ice sheet, its east coast, Chemnitz, the Antarctic plateau and coast
    lat, lng = np.array([72.0, 70.5, 50.83, -80.0, -66.8]), np.array([-40.0, -22.0, 12.92, 0.0, 110.6])
    assert near_sea(lat, lng).tolist() == [False, True, False, False, True]
    ice, inland = ice_mask(lat, lng, np.array([False, False, True, False, False]), np.zeros(5, np.float32))
    assert ice.tolist() == [True, True, False, True, True] and inland.tolist() == [True, False, False, True, False]
    # habitat cells count as ice from 90 % permanent snow and ice
    ice, _ = ice_mask(lat[:3], lng[:3], np.ones(3, bool), np.array([0.95, 0.5, 0.0], np.float32))
    assert ice.tolist() == [True, False, False]
    cap_lat, cap_lng = ice_cap_cells(set(), res=2)
    assert len(cap_lat) and (cap_lat > 59).all() and (cap_lat < 78.5).all() and not open_ocean(cap_lat, cap_lng).any()
