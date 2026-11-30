import math

import numpy as np
import torch

from model.io import DEFAULT_CURVE, Predictor, rate_to_score, score_to_rate
from model.loss import EncounterLoss
from model.model import _to_radians, create_model


def test_score_curve_anchor_and_inverse():
    assert math.isclose(float(rate_to_score(np.array(0.003))), 0.1, rel_tol=1e-9)
    rates = np.array([1e-5, 1e-3, 0.003, 0.05, 0.5])
    assert np.allclose(score_to_rate(rate_to_score(rates)), rates, rtol=1e-6)
    # every factor of ten in rate moves the score by `steepness` logit units
    s = rate_to_score(np.array([0.003, 0.03]))
    logit = np.log(s / (1 - s))
    assert math.isclose(logit[1] - logit[0], DEFAULT_CURVE['steepness'], rel_tol=1e-6)


def test_radians_match_float32_formula():
    x = torch.linspace(-180, 180, 1001)
    assert torch.allclose(_to_radians(x, 180.0), x * (math.pi / 180.0), atol=1e-6)
    w = torch.arange(1, 49, dtype=torch.float32)
    assert torch.allclose(_to_radians(w - 1.0, 24.0), 2 * math.pi * (w - 1) / 48, atol=1e-6)


def test_predictor_scores_apply_curve_floor_and_cap():
    model = create_model(n_species=4, n_env_features=1, model_scale=0.25, coord_harmonics=4, week_harmonics=4).eval()
    floor = np.array([0.0, 0.3, 0.25, 0.0], np.float32)
    cap = np.array([1.0, 1.0, 0.5, 1.0], np.float32)
    p = Predictor('release', model, ['a', 'b', 'c', 'd'], curve=DEFAULT_CURVE, floor=floor, cap=cap)
    lat, lng, week = [10.0, -40.0], [20.0, 100.0], [5, 30]
    s = p.scores(lat, lng, week)
    expected = np.minimum(np.maximum(rate_to_score(p.rates(lat, lng, week)), floor), cap)
    assert np.allclose(s, expected, atol=1e-6)
    assert (s[:, 1] >= 0.3 - 1e-7).all() and (s[:, 2] <= 0.5 + 1e-7).all()


def test_encounter_loss_learns_rates_and_ignores_other_groups():
    torch.manual_seed(0)
    rows, species = 3000, 6
    group = torch.tensor([0, 0, 0, 0, 1, 1])
    true = torch.tensor([0.5, 0.2, 0.05, 0.01, 0.3, 0.02])
    row_group = (torch.rand(rows) < 0.3).long()
    effort = torch.randint(1, 100, (rows,)).float()
    k = torch.binomial(effort[:, None].expand(rows, species), true.expand(rows, species))
    target = k / effort[:, None]
    mask = (group[None] == row_group[:, None]).float()
    target = target * mask  # other groups carry no information
    z = torch.zeros(species, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.1)
    loss_fn = EncounterLoss(c=5.0)
    for _ in range(400):
        opt.zero_grad()
        loss_fn(z.expand(rows, species), target, mask, effort).backward()
        opt.step()
    assert torch.allclose(torch.sigmoid(z).detach(), true, atol=0.02)


def test_export_wrapper_matches_predictor_with_per_species_anchor():
    from convert import ExportWrapper

    model = create_model(n_species=4, n_env_features=1, model_scale=0.25, coord_harmonics=4, week_harmonics=4).eval()
    curve = dict(DEFAULT_CURVE, f0_species=[0.003, 0.003, 0.001, 0.0005])
    floor = np.array([0.0, 0.3, 0.0, 0.0], np.float32)
    cap = np.array([1.0, 1.0, 0.5, 1.0], np.float32)
    p = Predictor('release', model, list('abcd'), curve=curve, floor=floor, cap=cap)
    wrapper = ExportWrapper(model, score_curve=curve, score_floor=torch.tensor(floor), score_cap=torch.tensor(cap)).eval()
    x = torch.tensor([[10.0, 20.0, 5.0], [-40.0, 100.0, 30.0]])
    with torch.no_grad():
        exported = wrapper(x).numpy()
    assert np.allclose(exported, p.scores(x[:, 0], x[:, 1], x[:, 2]), atol=1e-5)
    # a lower anchor raises the score of the same rate
    rate = p.rates(x[:, 0], x[:, 1], x[:, 2])
    assert np.allclose(rate_to_score(rate[:, 3], dict(DEFAULT_CURVE, f0=0.0005)), p.scores(x[:, 0], x[:, 1], x[:, 2])[:, 3], atol=1e-6)
    # a subset of outputs keeps its own anchor, floor and cap
    assert np.array_equal(p.scores(x[:, 0], x[:, 1], x[:, 2], columns=[3, 1, 2]),
                          p.scores(x[:, 0], x[:, 1], x[:, 2])[:, [3, 1, 2]])


def test_find_labels_checks_rows_and_ids(tmp_path):
    from model.io import find_labels

    ckpt = tmp_path / 'm.pt'
    (tmp_path / 'labels.txt').write_text('BN1\ta\tA\nBN9\tb\tB\n')  # another model, same row count
    assert find_labels(str(ckpt), 2, ['BN1', 'BN2']) is None
    assert find_labels(str(ckpt), 2) == str(tmp_path / 'labels.txt')  # without ids only the count is checked
    (tmp_path / 'm_Labels.txt').write_text('BN1\ta\tA\nBN2\tb\tB\n')
    assert find_labels(str(ckpt), 2, ['BN1', 'BN2']) == str(tmp_path / 'm_Labels.txt')
    assert find_labels(str(ckpt), 3, ['BN1', 'BN2', 'BN3']) is None


def test_v3_release_checkpoint_loads_with_its_labels(tmp_path):
    """V3.0.x release files (model_config + species_vocab, no score curve) still load: scores
    are the network's sigmoid, as in their ONNX exports, and the label file without the
    precision tag is found."""
    from model.io import find_labels, load

    model = create_model(n_species=3, n_env_features=5, model_scale=0.25, coord_harmonics=8, week_harmonics=4).eval()
    config = dict(n_species=3, n_env_features=5, model_scale=0.25, coord_harmonics=8, week_harmonics=4)
    vocab = dict(idx_to_species={0: '100034', 1: 'comcha', 2: '5219173'}, ocean_species=['100034'], ocean_buffer_km=25.0)
    path = tmp_path / 'BirdNET+_Geomodel_V3.0.4_Global_14K_FP32.pt'
    torch.save(dict(model_config=config, model_state_dict=model.state_dict(), species_vocab=vocab), path)
    (tmp_path / 'BirdNET+_Geomodel_V3.0.4_Global_14K_Labels.txt').write_text(
        '100034\tEpiaeschna heros\tSwamp Darner\ncomcha\tFringilla coelebs\tEurasian Chaffinch\n'
        '5219173\tCanis lupus\tGray Wolf\n')

    p = load(str(path))
    assert p.kind == 'release' and not p.predicts_rates and p.species == ['100034', 'comcha', '5219173']
    lat, lng, week = [50.8, -33.9], [12.9, 18.4], [22, 1]
    with torch.no_grad():
        logits = model(torch.tensor(lat), torch.tensor(lng), torch.tensor(week, dtype=torch.float32),
                       return_env=False)['species_logits'].numpy()
    assert np.allclose(p.scores(lat, lng, week), 1 / (1 + np.exp(-logits)), atol=1e-6)
    assert find_labels(str(path), 3, p.species) == str(tmp_path / 'BirdNET+_Geomodel_V3.0.4_Global_14K_Labels.txt')



def test_habitat_embedding_with_week():
    import torch
    from model.io import HabitatSeason, habitat_embedding, habitat_mlp
    env = habitat_mlp(4, 8, week_harmonics=2)
    assert isinstance(env, HabitatSeason)
    x = torch.randn(3, 4)
    a = habitat_embedding(env, x, torch.tensor([1., 1., 1.]))
    b = habitat_embedding(env, x, torch.tensor([25., 25., 25.]))
    assert a.shape == (3, 8) and not torch.allclose(a, b)  # the week changes the habitat term
    plain = habitat_mlp(4, 8)
    assert torch.allclose(habitat_embedding(plain, x, torch.tensor([1., 1., 1.])),
                          habitat_embedding(plain, x, torch.tensor([25., 25., 25.])))
    copy = habitat_mlp(4, 8, week_harmonics=2)
    copy.load_state_dict(env.state_dict())  # saved and loaded like the plain MLP


def test_habitat_week_climate():
    import numpy as np
    import torch
    from model.io import climate_columns, habitat_embedding, habitat_mlp
    names = [f'tavg_{m:02d}' for m in range(1, 13)] + [f'prec_{m:02d}' for m in range(1, 13)] + ['elev']
    mean, std = np.full(26, 100.0, np.float32), np.full(26, 50.0, np.float32)  # has-habitat flag first
    clim = climate_columns(names, mean, std)
    assert clim['tavg_idx'][0] == 1 and clim['prec_idx'][11] == 24
    env = habitat_mlp(26, 8, week_harmonics=0, climate=clim)
    x = torch.zeros(2, 26)
    x[:, 7] = 2.0  # July much warmer than the other months (normalized units)
    july, january = env._week_climate(x, torch.tensor([27., 27.])), env._week_climate(x, torch.tensor([3., 3.]))
    assert (july[:, 0] > january[:, 0]).all()  # the week's temperature follows the monthly column
    assert torch.allclose(env._week_climate(x[:1], torch.tensor([27.])), july[:1])  # no dependence on the batch
    assert habitat_embedding(env, x, torch.tensor([27., 3.])).shape == (2, 8)
