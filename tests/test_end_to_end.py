"""The documented chain on tiny synthetic data, through the command-line entry points.

GBIF records -> gbif_map -> gbif_targets (naturalist effort) -> dataset -> train_teacher ->
distill (envelope, floors, ocean) -> package -> convert (ONNX, INT8) -> predict.
Small enough to run on a CPU in well under a minute.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EBIRD = '4fa7b334-ce0d-4e88-aaae-2e0c138d049e'
COLUMNS = ['recordedBy', 'recordedByID', 'individualCount', 'year', 'month', 'day', 'decimalLatitude',
           'decimalLongitude', 'coordinateUncertaintyInMeters', 'datasetKey', 'hasGeospatialIssues', 'classKey',
           'speciesKey']
SPECIES = [  # gbif key, class key, birdnet id, group, eBird code, home (lat, lng), months
    (101, 212, 'BN00001', 'Aves', 'aaa1', (50.8, 12.9), range(1, 13)),
    (102, 212, 'BN00002', 'Aves', 'bbb1', (50.8, 12.9), range(4, 10)),
    (103, 212, 'BN00003', 'Aves', 'ccc1', (-1.3, 36.8), range(1, 13)),
    (201, 359, 'BN20001', 'Mammalia', '', (50.8, 12.9), range(1, 13)),
    (301, 216, 'BN30001', 'Insecta', '', (-1.3, 36.8), range(3, 11)),
]


def run(*args: str) -> str:
    out = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    import h3

    d = tmp_path_factory.mktemp('e2e')
    rng = np.random.default_rng(0)
    rows = []
    for observer in range(60):
        home = [(50.8, 12.9), (-1.3, 36.8)][observer % 2]
        for _ in range(40):
            month, day = int(rng.integers(1, 13)), int(rng.integers(1, 29))
            lat, lng = home[0] + rng.normal(0, 0.3), home[1] + rng.normal(0, 0.3)
            dataset = EBIRD if observer % 3 else 'inat'
            for key, cls, _, group, _, where, months in SPECIES:
                if where != home or month not in months or rng.random() > 0.6:
                    continue
                if group != 'Aves' and dataset == EBIRD and rng.random() > 0.2:
                    continue  # a few non-bird records in eBird's dataset: counted in no shared effort
                rows.append([f'obs{observer}', '', '1', '2020', str(month), str(day), f'{lat:.4f}', f'{lng:.4f}',
                             '', dataset, 'false', str(cls), str(key)])
    text = '\t'.join(COLUMNS) + '\n' + '\n'.join('\t'.join(r) for r in rows) + '\n'
    (d / 'occurrence.txt').write_text(text)

    pd.DataFrame([dict(birdnet_id=b, scientific_name=f'Species {b}', common_name=f'Species {b}', taxon_group=g,
                       ebird_code=c, gbif_key=k, how='gbif_id') for k, _, b, g, c, _, _ in SPECIES]
                 ).to_csv(d / 'species.csv', index=False)
    taxonomy = [dict(birdnet_id=b, scientific_name=f'Species {b}', common_name=f'Species {b}', taxon_group=g,
                     record_type='species', ebird_code=c, gbif_id=str(k)) for k, _, b, g, c, _, _ in SPECIES]
    taxonomy.append(dict(birdnet_id='BN22686', scientific_name='Homo sapiens', common_name='Human',
                         taxon_group='Mammalia', record_type='species', ebird_code='', gbif_id=''))
    pd.DataFrame(taxonomy).to_csv(d / 'taxonomy.csv', index=False)
    (d / 'ubiquitous.csv').write_text('birdnet_id,name,kind,floor,top,full_at,city_loss\nBN22686,Human,human,0.30,0.50,100,0\n')

    cells = sorted({c for la, lo in [(50.8, 12.9), (-1.3, 36.8)] for c in h3.grid_disk(h3.latlng_to_cell(la, lo, 5), 8)})
    habitat = pd.DataFrame({'h3': cells, 'bio01': rng.normal(10, 5, len(cells)), 'bio12': rng.normal(800, 100, len(cells)),
                            'elev': rng.normal(400, 300, len(cells)), 'n_px': 250})
    habitat[sorted(habitat.columns)].to_parquet(d / 'habitat.parquet')
    pd.DataFrame({'h3': cells, 'pop_density': rng.uniform(0, 300, len(cells)), 'built': rng.uniform(0, 0.3, len(cells))}
                 ).to_parquet(d / 'population.parquet')
    return d


def test_documented_chain(work):
    d = str(work)
    with open(work / 'occurrence.txt', 'rb') as f:
        out = subprocess.run([sys.executable, '-m', 'pipeline.gbif_map', f'{d}/map', '--workers', '1'], stdin=f,
                             cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    run('-m', 'pipeline.gbif_targets', f'{d}/map', f'{d}/species.csv', f'{d}/targets', '--effort', 'naturalist',
        '--threads', '1', '--mem', '1GB')
    run('-m', 'pipeline.dataset', f'{d}/targets', f'{d}/species.csv', f'{d}/habitat.parquet', f'{d}/train.npz',
        '--threads', '1', '--mem', '1GB')
    z = np.load(f'{d}/train.npz')
    assert list(z['groups']) == ['Aves', 'Other'] and len(z['species']) == len(SPECIES)

    run('train_teacher.py', f'{d}/train.npz', f'{d}/runs', '--tag', 'teacher', '--scale', '0.25',
        '--epochs', '2', '--batch-size', '64', '--device', 'cpu')
    run('train_teacher.py', f'{d}/train.npz', f'{d}/runs', '--tag', 'teacher1', '--scale', '0.25',
        '--epochs', '1', '--batch-size', '64', '--device', 'cpu', '--seed', '1')
    log = run('distill.py', f'{d}/train.npz', f'{d}/runs/teacher.pt', f'{d}/habitat.parquet', f'{d}/runs', '--tag', 'student',
        '--more-teachers', f'{d}/runs/teacher1.pt', '--ema', '0.9',
        '--scale', '0.25', '--coord-harmonics', '4', '--steps', '60', '--batch-size', '64', '--envelope', '2', '--bottleneck', '16', '--film', '8', '--pool-km', '20', '--pool-elev', '300', '--pool-pelagic', '0.2',
        '--ubiquitous', f'{d}/ubiquitous.csv', '--population', f'{d}/population.parquet')
    assert '2 teachers' in log
    assert (work / 'runs' / 'student_ema.pt').exists()
    run('package.py', f'{d}/runs/student.pt', f'{d}/taxonomy.csv', f'{d}/ubiquitous.csv', f'{d}/release', '--name', 'gm')
    teacher = subprocess.run([sys.executable, 'package.py', f'{d}/runs/teacher.pt', f'{d}/taxonomy.csv',
                              f'{d}/ubiquitous.csv', f'{d}/release', '--name', 'teacher'], cwd=ROOT, capture_output=True,
                             text=True, timeout=600)
    assert teacher.returncode != 0 and 'teacher checkpoint' in teacher.stderr
    run('convert.py', '--checkpoint', f'{d}/release/gm.pt', '--outdir', f'{d}/exports', '--formats', 'onnx', 'onnx_int8',
        'torchscript', '--device', 'cpu')

    import onnxruntime as ort

    from model.io import load
    release = load(f'{d}/release/gm.pt')
    x = np.array([[50.8, 12.9, 22], [-1.3, 36.8, 5]], np.float32)
    onnx_scores = ort.InferenceSession(f'{d}/exports/geomodel.onnx').run(None, {'input': x})[0]
    assert np.allclose(release.scores(x[:, 0], x[:, 1], x[:, 2]), onnx_scores, atol=1e-4)
    # TorchScript is a complete model too: scores out, nothing to apply afterwards
    ts_scores = torch.jit.load(f'{d}/exports/geomodel.pt')(torch.from_numpy(x)).numpy()
    assert np.allclose(ts_scores, onnx_scores, atol=1e-4)
    human = release.species.index('BN22686')
    assert (onnx_scores[:, human] >= 0.30 - 1e-4).all()  # the floor holds in the export
    assert release.extra['codes'][:3] == ['aaa1', 'bbb1', 'ccc1']
    exported = [line.split('\t')[0] for line in open(f'{d}/exports/labels.txt', encoding='utf-8')]
    assert exported == release.species  # the label file travels with the exports, in output order

    f0 = dict(zip(release.species, release.curve['f0_species']))  # default: non-birds have their own anchor
    assert f0['BN00001'] == 0.003 and f0['BN20001'] == 0.001 and f0['BN22686'] == 0.003  # human keeps the common anchor
    run('package.py', f'{d}/runs/student.pt', f'{d}/taxonomy.csv', f'{d}/ubiquitous.csv', f'{d}/release', '--name', 'gm2',
        '--nonbird-f0', '0.003')
    assert 'f0_species' not in load(f'{d}/release/gm2.pt').curve  # one anchor for all

    listing = run('predict.py', f'{d}/release/gm.pt', '--lat', '50.8', '--lon', '12.9', '--week', '22', '--threshold', '0')
    assert 'Human' in listing


def test_modeled_effort_counts_only_days_with_modeled_species(work):
    """--effort modeled: non-eBird observer-days with a modeled species; plant-only days do not count."""
    import h3
    d = str(work)
    # add unmodeled plant records (key 999) on extra observer-days, non-eBird
    text = (work / 'occurrence.txt').read_text()
    rng = np.random.default_rng(1)
    extra = []
    for i in range(300):
        extra.append('\t'.join([f'plant{i%7}', '', '1', '2021', str(int(rng.integers(1,13))), str(int(rng.integers(1,29))),
                                f'{50.8+rng.normal(0,.3):.4f}', f'{12.9+rng.normal(0,.3):.4f}', '', 'inat', 'false', '6', '999']))
    # and a few NULL species keys
    extra.append('\t'.join(['x', '', '1', '2021', '5', '5', '50.8', '12.9', '', 'inat', 'false', '6', '']))
    (work / 'occ2.txt').write_text(text + '\n'.join(extra) + '\n')
    with open(work / 'occ2.txt', 'rb') as f:
        out = subprocess.run([sys.executable, '-m', 'pipeline.gbif_map', f'{d}/map2', '--workers', '1'], stdin=f,
                             cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    for eff in ('naturalist', 'modeled'):
        run('-m', 'pipeline.gbif_targets', f'{d}/map2', f'{d}/species.csv', f'{d}/t_{eff}', '--effort', eff,
            '--threads', '1', '--mem', '1GB')
    m = pd.concat([pd.read_parquet(p) for p in sorted(Path(f'{d}/map2').glob('part_*.parquet'))])
    m['dataset_key'] = m['dataset_key'].astype(str)
    keys = {k for k, *_ in SPECIES}
    m['cell5'] = [int(h3.str_to_int(h3.cell_to_parent(h3.int_to_str(int(c)), 5))) for c in m.cell6]
    sel = m[(m.dataset_key != EBIRD) & m.species_key.isin(keys)]
    ref = sel.drop_duplicates(['cell5', 'week', 'year', 'month', 'day', 'observer']).groupby(['cell5', 'week']).size()
    eff = {e: pd.read_parquet(f'{d}/t_{e}/effort_res5.parquet') for e in ('naturalist', 'modeled')}
    o = eff['modeled'][eff['modeled'].grp == 'Other'].set_index(['cell', 'week']).n
    o.index = o.index.set_names(['cell5', 'week'])
    o = o.sort_index(); ref = ref.sort_index()
    assert eff['naturalist'][eff['naturalist'].grp == 'Other'].n.sum() > o.sum()  # plant days only count there
    assert (o.astype(int).values == ref.values).all() and list(o.index) == list(ref.index)
    # k <= n for non-birds: their eBird-dataset records are left out of k as they are of n
    for e in ('naturalist', 'modeled'):
        sp = pd.read_parquet(f'{d}/t_{e}/species_res5.parquet')
        j = sp[sp.grp == 'Other'].merge(eff[e][eff[e].grp == 'Other'], on=['cell', 'week', 'grp'], how='left')
        assert j.n.notna().all() and (j.k <= j.n).all() and (j.k_w <= j.n_w + 1e-4).all()
    # Aves rows identical between modes
    a = lambda e: eff[e][eff[e].grp == 'Aves'].sort_values(['cell', 'week']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a('naturalist'), a('modeled'))

    # bird source: eBird's checklists only, or eBird where a cell and week has enough of them
    birds = m[m.class_key == 212]
    days = ['cell5', 'week', 'year', 'month', 'day', 'observer']
    assert (birds.dataset_key == EBIRD).any() and (birds.dataset_key != EBIRD).any()
    n_all = birds.drop_duplicates(days).groupby(['cell5', 'week']).size()
    n_eb = birds[birds.dataset_key == EBIRD].drop_duplicates(days).groupby(['cell5', 'week']).size()
    for source, min_eb in (('ebird', 0), ('prefer-ebird', 2)):
        out = f'{d}/t_{source}'
        run('-m', 'pipeline.gbif_targets', f'{d}/map2', f'{d}/species.csv', out, '--effort', 'naturalist',
            '--bird-source', source, '--min-ebird', str(max(min_eb, 1)), '--threads', '1', '--mem', '1GB')
        e = pd.read_parquet(f'{out}/effort_res5.parquet')
        got = e[e.grp == 'Aves'].set_index(['cell', 'week']).n.astype(int)
        got.index = got.index.set_names(['cell5', 'week'])
        if source == 'ebird':
            want = n_eb
        else:  # eBird where it has at least min_eb observer-days, all datasets elsewhere
            want = pd.Series({k: (n_eb[k] if n_eb.get(k, 0) >= min_eb else v) for k, v in n_all.items()})
            assert (want != n_all).any() and (n_eb.reindex(n_all.index, fill_value=0) < min_eb).any()
        assert got.sort_index().to_dict() == want.astype(int).sort_index().to_dict()
        sp = pd.read_parquet(f'{out}/species_res5.parquet')
        j = sp.merge(e, on=['cell', 'week', 'grp'], how='left')
        assert j.n.notna().all() and (j.k <= j.n).all()
        # non-bird rows do not depend on the bird source
        o = lambda t: t[t.grp == 'Other'].sort_values(['cell', 'week']).reset_index(drop=True)
        pd.testing.assert_frame_equal(o(e), o(eff['naturalist']))



def test_tiered_bird_source(tmp_path):
    """--bird-source tiered: where eBird is thin, birds come from eBird plus list-like datasets
    (many species per observer-day) if those reach --min-ebird observer-days; incidental datasets drop out there."""
    rows = []
    def add(obs, day, dataset, keys, cls='212'):
        for k in keys:
            rows.append([obs, '', '1', '2021', '5', str(day), '50.8000', '12.9000', '', dataset, 'false', cls, str(k)])
    add('e1', 8, EBIRD, [101, 102])                                # one eBird observer-day: below --min-ebird 2
    add('a1', 9, 'atlas', [101, 102] + list(range(1000, 1016)))    # list-like: 18 bird records per observer-day
    add('a2', 10, 'atlas', [101, 102] + list(range(1000, 1016)))
    for i, day in enumerate((11, 12, 13)):
        add(f'i{i}', day, 'inat', [102])                           # incidental: one record per observer-day
    add('a1', 9, 'atlas', [201], cls='359')                        # the same mammal, observer and day in two datasets
    add('a1', 9, 'inat', [201], cls='359')
    for i in range(20):  # a dataset without observer names: 20 single records on one date, one of them here
        rows.append(['', '', '1', '2021', '5', '14', f'{50.8 - 2 * i:.4f}', '12.9000', '', 'museum', 'false', '212', '101'])
    (tmp_path / 'occ.txt').write_text('\t'.join(COLUMNS) + '\n' + '\n'.join('\t'.join(r) for r in rows) + '\n')
    pd.DataFrame([dict(birdnet_id=b, scientific_name=f'Species {b}', common_name=f'Species {b}', taxon_group=g,
                       ebird_code=c, gbif_key=k, how='gbif_id') for k, _, b, g, c, _, _ in SPECIES]
                 ).to_csv(tmp_path / 'species.csv', index=False)
    with open(tmp_path / 'occ.txt', 'rb') as f:
        out = subprocess.run([sys.executable, '-m', 'pipeline.gbif_map', f'{tmp_path}/map', '--workers', '1'], stdin=f,
                             cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    got = {}
    for source in ('prefer-ebird', 'tiered'):
        run('-m', 'pipeline.gbif_targets', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/{source}',
            '--bird-source', source, '--min-ebird', '2', '--threads', '1', '--mem', '1GB')
        e = pd.read_parquet(f'{tmp_path}/{source}/effort_res5.parquet')
        sp = pd.read_parquet(f'{tmp_path}/{source}/species_res5.parquet')
        home = sp[sp.birdnet_id == 'BN00002'].cell.iloc[0]
        here = e[(e.grp == 'Aves') & (e.cell == home)]
        got[source] = (int(here.n.sum()), int(sp[sp.birdnet_id == 'BN00002'].k.sum()),
                       int(sp[sp.birdnet_id == 'BN20001'].k.sum()))
        j = sp.merge(e, on=['cell', 'week', 'grp'])
        assert (j.k <= j.n).all()
    assert got['prefer-ebird'] == (7, 6, 1)  # eBird too thin: every dataset; the mammal's observer-day counts once
    assert got['tiered'] == (3, 3, 1)        # eBird + atlas lists; incidental and museum records are left out
    run('-m', 'pipeline.gbif_targets', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/tiered3',
        '--min-ebird', '2', '--threads', '1', '--mem', '1GB', '--chunks', '4')
    for name, by in (('species', ['cell', 'week', 'grp', 'birdnet_id']), ('effort', ['cell', 'week', 'grp'])):
        a, b = (pd.read_parquet(f'{tmp_path}/{t}/{name}_res5.parquet').sort_values(by).reset_index(drop=True)
                for t in ('tiered', 'tiered3'))
        pd.testing.assert_frame_equal(a, b)


def test_species_matched_by_reported_name(tmp_path):
    """Lumped GBIF keys are split by place, genus changes follow the reported name, and subspecies
    raised to species take their records and the binomial records around them, also where only
    other datasets name the split species or only outside evidence tells the species apart. Bulk uploads under one observer name are left out."""
    import h3

    rng = np.random.default_rng(1)
    europe, kenya, sweden, spain = (50.8, 12.9), (-1.3, 36.8), (59.3, 18.1), (40.4, -3.7)
    new_york, jamaica = (40.7, -74.0), (18.1, -77.3)
    rows = []
    def add(obs, where, dataset, key, name, taxon):
        lat, lng = where[0] + rng.normal(0, 0.2), where[1] + rng.normal(0, 0.2)
        rows.append([f'o{obs}', '', '1', '2021', str(rng.integers(1, 13)), str(rng.integers(1, 29)), f'{lat:.4f}',
                     f'{lng:.4f}', '', dataset, 'false', '212', key, name, taxon])
    for i in range(40):
        # GBIF lumps moorhen and gallinule under key 401; eBird reports them by name, iNat records carry the key only
        add(i, europe, EBIRD, '401', 'Gallinula chloropus', '401')
        add(100 + i, kenya, EBIRD, '401', 'Gallinula galeata Lichtenstein, 1818', '9401')
        add(200 + i, europe, 'inat', '401', '', '401')
        add(300 + i, kenya, 'inat', '401', '', '401')
        # genus change: the stage-2 key 402 has no records; eBird records have no species key, iNat uses the old key 403
        add(400 + i, europe, EBIRD, '', 'Thinornis dubius', '9499')
        add(500 + i, europe, 'inat', '403', 'Charadrius dubius', '403')
        # hooded crow, a former subspecies: GBIF files it under the carrion crow key 404 as subspecies 9404
        add(600 + i, sweden, 'inat', '404', 'Corvus corone cornix' if i < 10 else 'Corvus corone', '9404' if i < 10 else '404')
        add(700 + i, spain, 'inat', '404', 'Corvus corone corone' if i < 10 else 'Corvus corone', '404')
    for i in range(40):
        # a split that eBird reports under the lumped name: other datasets use the name of the split species
        # where it lives, or a subspecies that stays with the lumped name
        add(800 + i, new_york, EBIRD, '406', 'Setophaga petechia', '406')
        add(900 + i, jamaica, EBIRD, '406', 'Setophaga petechia', '406')
        if i < 10:
            add(1000 + i, new_york, 'inat', '407', 'Setophaga petechia aestiva' if i == 0 else 'Setophaga aestiva', '407')
            add(1100 + i, jamaica, 'inat', '406', 'Setophaga petechia eoa', '406')
    oregon, seattle, ohio, medford = (45.5, -122.7), (47.6, -122.3), (40.0, -83.0), (42.3, -122.9)
    for i in range(40):
        # a split with no trace in the download: recordings outside it say which species lives where
        for j, place in enumerate((oregon, seattle, ohio, medford)):
            add(1200 + 100 * j + i, place, EBIRD, '408', 'Cistothorus palustris', '408')
    south_africa, veracruz = (-24.0, 26.0), (19.0, -96.7)
    for i in range(40):
        # an atlas that reports GBIF's lumped key without a name: in the south it means the southern species,
        # although iNat, which names both, keeps its few northern-named records
        add(2000 + i, south_africa, 'atlas', '416', '', '416')
        if i < 10:
            add(2100 + i, south_africa, 'inat', '417', 'Tockus rufirostris', '417')
        if i < 4:
            add(2200 + i, south_africa, 'inat', '416', 'Tockus erythrorhynchus', '416')
        # records under a split name that follow a broader concept than the model's: labelled recordings win
        add(2300 + i, veracruz, EBIRD, '418', 'Piaya cayana', '418')
        if i < 10:
            add(2400 + i, veracruz, 'inat', '418', 'Piaya mexicana', '418')
    add(2290, south_africa, 'inat', '417', 'Tockus erythrorhynchus rufirostris', '417')  # links the two names
    poland = (52.2, 21.0)
    for i in range(40):
        # a subspecies under another name than the species it became: GBIF's key says which species it is
        add(1500 + i, poland, 'inat', '410' if i < 10 else '409', 'Anser fabalis rossicus' if i < 10 else 'Anser fabalis',
            '410' if i < 10 else '409')
    add(1540, spain, 'inat', '410', 'Anser fabalis serrirostris', '410')  # the record that links the two names
    for i in range(40):
        # a subspecies that GBIF files under a species the name cannot mean: its key decides nothing
        add(1550 + i, kenya, 'inat', '415' if i < 10 else '414', 'Cyornis whitei lekhakuni' if i < 10 else 'Cyornis whitei',
            '415' if i < 10 else '414')
    portugal = (38.7, -9.1)
    for i in range(40):
        # eBird names the Iberian Chiffchaff itself, so its plain chiffchaffs stay Common Chiffchaffs although
        # the subspecies records around them are ibericus
        add(1600 + i, portugal, EBIRD, '411', 'Phylloscopus collybita', '411')
        if i < 10:
            add(1700 + i, portugal, EBIRD, '412', 'Phylloscopus ibericus', '412')
            add(1800 + i, portugal, 'inat', '412', 'Phylloscopus collybita ibericus', '412')
    denmark = (55.7, 12.6)
    for i in range(40):
        # a few records under the split name where the lumped name's own species lives: iNat names both, so its
        # plain records say that the atlas's records are of the name's own species
        add(2500 + i, denmark, 'inat', '419', 'Circus cyaneus', '419')
        add(2600 + i, denmark, 'atlas', '419', 'Circus cyaneus', '419')
        if i < 6:
            add(2700 + i, denmark, 'inat', '420', 'Circus hudsonius', '420')
    add(2790, new_york, 'inat', '420', 'Circus cyaneus hudsonius', '420')  # links the two names
    # two records of a second species split from the name, which iNat does not report by name, among 47 votes
    # next to iNat's plain records: too few to set them aside (fixed place, so that all fall in one region)
    for i in range(66):
        name, taxon = (('Circus cyaneus', '419') if i < 19 else ('Circus cyaneus cyaneus', '9419') if i < 39
                       else ('Circus hudsonius', '420') if i < 64 else ('Circus cyaneus cinereus', '9430'))
        rows.append([f'o{3300 + i}', '', '1', '2021', '5', str(1 + i % 28), '57.0000', '-4.0000', '', 'inat', 'false',
                     '212', '420' if taxon == '420' else '419', name, taxon])
    maryland = (39.0, -76.5)
    for i in range(40):
        # a trinomial that GBIF matched only to the binomial's species links nothing: the atlas's Red-eyed
        # Vireos do not become White-eyed Vireos where iNat reports many of those
        add(2800 + i, maryland, 'atlas', '421', 'Vireo olivaceus', '421')
        if i < 20:
            add(2900 + i, maryland, 'inat', '422', 'Vireo griseus', '422')
    add(2990, maryland, 'inat', '421', 'Vireo olivaceus griseus', '421')
    china, borneo = (32.7, 114.9), (4.5, 115.5)
    for i in range(40):
        # eBird names one species split from the name (Bornean) but not the other one (Northern): its plain
        # records in China are not votes for the name's own species
        add(3000 + i, china, EBIRD, '423', 'Enicurus leschenaulti', '423')
        if i < 3:
            add(3100 + i, china, 'inat', '423', 'Enicurus leschenaulti sinensis', '9425')
        if i < 10:
            add(3200 + i, borneo, EBIRD, '424', 'Enicurus borneensis', '424')
    add(3290, borneo, 'inat', '423', 'Enicurus leschenaulti borneensis', '9424')
    # a domestic form: iNat files pet ferrets in the Netherlands as "Mustela putorius furo" and names
    # "Mustela furo" in New Zealand, where only feral ferrets live; its plain polecat records in the
    # Netherlands keep the atlas's records with the polecat (fixed places, one region each)
    def mammal(obs, where, dataset, name, taxon):
        rows.append([f'o{obs}', '', '1', '2021', '5', str(1 + obs % 28), f'{where[0]:.4f}', f'{where[1]:.4f}', '',
                     dataset, 'false', '359', '425', name, taxon])
    netherlands, new_zealand = (52.8, 5.5), (-41.3, 174.8)
    for i in range(30):
        mammal(3400 + i, netherlands, 'atlas', 'Mustela putorius', '425')
        if i < 12:
            mammal(3500 + i, netherlands, 'inat', 'Mustela putorius furo', '9426')
        if i < 5:
            mammal(3600 + i, netherlands, 'inat', 'Mustela putorius', '425')
        if i < 2:
            mammal(3650 + i, netherlands, 'inat', 'Mustela furo', '425')
        if i < 20:
            mammal(3700 + i, new_zealand, 'atlas', 'Mustela putorius', '425')
        if i < 10:
            mammal(3800 + i, new_zealand, 'inat', 'Mustela furo', '425')
        # southern Sweden: 3 ferret records do not make the atlas's 20 polecats ferrets
        if i < 20:
            mammal(3850 + i, (56.0, 15.0), 'atlas', 'Mustela putorius', '425')
        if i < 3:
            mammal(3880 + i, (56.0, 15.0), 'inat', 'Mustela furo', '425')
    # a subspecies label far from where its species lives: an atlas in France files a few Little Bitterns
    # under the Australian subspecies; the Black-backed Bittern is recorded by name only in Australia
    france, victoria = (46.5, 0.5), (-37.8, 145.0)
    for i in range(30):
        name, taxon = ('Ixobrychus minutus dubius', '9427') if i < 8 else ('Ixobrychus minutus', '426')
        rows.append([f'o{3900 + i}', '', '1', '2021', '6', str(1 + i % 28), f'{france[0]:.4f}', f'{france[1]:.4f}', '',
                     'atlas', 'false', '212', '426', name, taxon])
        if i < 10:
            rows.append([f'o{4000 + i}', '', '1', '2021', '6', str(1 + i % 28), f'{victoria[0]:.4f}', f'{victoria[1]:.4f}',
                         '', 'inat', 'false', '212', '426', 'Ixobrychus dubius', '426'])
    # a name's own species under its current name: eBird reports Kentish Plovers in Taiwan as "Anarhynchus
    # alexandrinus" and White-faced Plovers by name (in Guangdong); its Kentish records outvote another dataset's
    # 7 White-faced subspecies records, so the atlas's plain "Charadrius alexandrinus" are Kentish Plovers
    taiwan, guangdong = (24.7, 121.1), (23.0, 113.5)
    def plover(obs, where, dataset, name, taxon):
        rows.append([f'o{obs}', '', '1', '2021', str(1 + obs % 12), str(1 + obs % 28), f'{where[0]:.4f}',
                     f'{where[1]:.4f}', '', dataset, 'false', '212', '427', name, taxon])
    for i in range(30):
        plover(4100 + i, taiwan, 'atlas', 'Charadrius alexandrinus', '427')
        if i < 20:
            plover(4200 + i, taiwan, EBIRD, 'Anarhynchus alexandrinus', '427')
        if i < 7:
            plover(4300 + i, taiwan, 'tw', 'Charadrius alexandrinus dealbatus', '9428')
        if i < 5:
            plover(4400 + i, guangdong, EBIRD, 'Anarhynchus dealbatus', '428')
    # a name outside the model: the White Admiral is no model species, and one subspecies record links its name
    # to the Southern White Admiral; its records stay out, in Provence among Southern White Admirals and in England
    provence, england = (43.7, 6.0), (52.0, -1.0)
    def admiral(obs, where, dataset, name, key, taxon):
        rows.append([f'o{obs}', '', '1', '2021', '6', str(1 + obs % 28), f'{where[0]:.4f}', f'{where[1]:.4f}', '',
                     dataset, 'false', '216', key, name, taxon])
    for i in range(30):
        admiral(4500 + i, provence, 'atlas', 'Limenitis camilla', '429', '429')
        admiral(4600 + i, england, 'atlas', 'Limenitis camilla', '429', '429')
        if i < 20:
            admiral(4700 + i, provence, 'inat', 'Limenitis reducta', '430', '430')
        if i < 6:
            admiral(4800 + i, provence, 'inat', 'Limenitis camilla reducta', '429', '9431')
    for i in range(10):  # a species eBird's dataset leaves out, where eBird has checklists
        add(1900 + i, europe, 'inat', '413', 'Ara ambiguus', '413')
    for i in range(30):  # a garden count uploaded under one observer name: 30 places on one date
        rows.append(['NABU', '', '1', '2021', '1', '8', f'{48 + i * 0.25:.4f}', f'{8 + i * 0.2:.4f}', '', 'nabu', 'false',
                     '212', '405', 'Fringilla montifringilla', '405'])
    cols = COLUMNS + ['verbatimScientificName', 'taxonKey']
    (tmp_path / 'occ.txt').write_text('\t'.join(cols) + '\n' + '\n'.join('\t'.join(r) for r in rows) + '\n')
    with open(tmp_path / 'occ.txt', 'rb') as f:
        out = subprocess.run([sys.executable, '-m', 'pipeline.gbif_map', f'{tmp_path}/map', '--workers', '1'],
                             stdin=f, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    pd.DataFrame([
        dict(birdnet_id='BN40001', scientific_name='Gallinula chloropus', taxon_group='Aves', gbif_key='401'),
        dict(birdnet_id='BN40002', scientific_name='Gallinula galeata', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40003', scientific_name='Thinornis dubius', taxon_group='Aves', gbif_key='402',
             aliases='Charadrius dubius'),
        dict(birdnet_id='BN40004', scientific_name='Corvus corone', taxon_group='Aves', gbif_key='404'),
        dict(birdnet_id='BN40005', scientific_name='Corvus cornix', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40006', scientific_name='Fringilla montifringilla', taxon_group='Aves', gbif_key='405'),
        dict(birdnet_id='BN40007', scientific_name='Setophaga petechia', taxon_group='Aves', gbif_key='406'),
        dict(birdnet_id='BN40008', scientific_name='Setophaga aestiva', taxon_group='Aves', gbif_key='407'),
        dict(birdnet_id='BN40009', scientific_name='Cistothorus palustris', taxon_group='Aves', gbif_key='408'),
        dict(birdnet_id='BN40013', scientific_name='Phylloscopus collybita', taxon_group='Aves', gbif_key='411'),
        dict(birdnet_id='BN40014', scientific_name='Phylloscopus ibericus', taxon_group='Aves', gbif_key='412'),
        dict(birdnet_id='BN40015', scientific_name='Ara ambiguus', taxon_group='Aves', gbif_key='413'),
        dict(birdnet_id='BN40011', scientific_name='Anser fabalis', taxon_group='Aves', gbif_key='409'),
        dict(birdnet_id='BN40016', scientific_name='Cyornis whitei', taxon_group='Aves', gbif_key='414'),
        dict(birdnet_id='BN40017', scientific_name='Cyornis banyumas', taxon_group='Aves', gbif_key='415'),
        dict(birdnet_id='BN40012', scientific_name='Anser serrirostris', taxon_group='Aves', gbif_key='410'),
        dict(birdnet_id='BN40010', scientific_name='Cistothorus paludicola', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40018', scientific_name='Tockus erythrorhynchus', taxon_group='Aves', gbif_key='416'),
        dict(birdnet_id='BN40019', scientific_name='Tockus rufirostris', taxon_group='Aves', gbif_key='417'),
        dict(birdnet_id='BN40020', scientific_name='Piaya cayana', taxon_group='Aves', gbif_key='418'),
        dict(birdnet_id='BN40021', scientific_name='Piaya mexicana', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40022', scientific_name='Circus cyaneus', taxon_group='Aves', gbif_key='419'),
        dict(birdnet_id='BN40023', scientific_name='Circus hudsonius', taxon_group='Aves', gbif_key='420'),
        dict(birdnet_id='BN40024', scientific_name='Vireo olivaceus', taxon_group='Aves', gbif_key='421'),
        dict(birdnet_id='BN40025', scientific_name='Vireo griseus', taxon_group='Aves', gbif_key='422'),
        dict(birdnet_id='BN40026', scientific_name='Piaya insulana', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40027', scientific_name='Enicurus leschenaulti', taxon_group='Aves', gbif_key='423'),
        dict(birdnet_id='BN40028', scientific_name='Enicurus borneensis', taxon_group='Aves', gbif_key='424'),
        dict(birdnet_id='BN40029', scientific_name='Enicurus sinensis', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40030', scientific_name='Circus cinereus', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40031', scientific_name='Mustela putorius', taxon_group='Mammalia', gbif_key='425'),
        dict(birdnet_id='BN40032', scientific_name='Mustela furo', taxon_group='Mammalia', gbif_key=''),
        dict(birdnet_id='BN40033', scientific_name='Ixobrychus minutus', taxon_group='Aves', gbif_key='426'),
        dict(birdnet_id='BN40034', scientific_name='Ixobrychus dubius', taxon_group='Aves', gbif_key=''),
        dict(birdnet_id='BN40035', scientific_name='Anarhynchus alexandrinus', taxon_group='Aves', gbif_key='427',
             aliases='Charadrius alexandrinus'),
        dict(birdnet_id='BN40036', scientific_name='Anarhynchus dealbatus', taxon_group='Aves', gbif_key='428',
             aliases='Charadrius dealbatus'),
        dict(birdnet_id='BN40037', scientific_name='Limenitis reducta', taxon_group='Insecta', gbif_key='430'),
    ]).to_csv(tmp_path / 'species.csv', index=False)
    # labelled recordings: 8 Western Marsh Wrens in Oregon, 6 Marsh Wrens in Ohio, one without coordinates,
    # 3 Marsh Wrens in Medford (next to Oregon's region; too few for a vote, but all one species)
    # archive A labels both species; archive B does not label the split one, so its Marsh Wrens in Oregon say nothing
    # squirrel cuckoos: 6 Common in Veracruz, 6 Mexican on the Pacific slope (archive A); archive C labels a
    # second species split from Piaya cayana (6 in Kenya) but not the Mexican one, so its 6 Common in Jalisco
    # say nothing there
    jalisco = (20.7, -103.3)
    pd.DataFrame(dict(birdnet_id=['BN40010'] * 8 + ['BN40009'] * 7 + ['BN40009'] * 3 + ['BN40009'] * 20
                      + ['BN40020'] * 6 + ['BN40021'] * 6 + ['BN40026'] * 6 + ['BN40020'] * 6,
                      lat=[oregon[0]] * 8 + [ohio[0]] * 6 + [None] + [medford[0]] * 3 + [oregon[0]] * 20
                      + [veracruz[0]] * 6 + [jalisco[0]] * 6 + [kenya[0]] * 6 + [jalisco[0]] * 6,
                      lon=[oregon[1]] * 8 + [ohio[1]] * 6 + [None] + [medford[1]] * 3 + [oregon[1]] * 20
                      + [veracruz[1]] * 6 + [jalisco[1]] * 6 + [kenya[1]] * 6 + [jalisco[1]] * 6,
                      source=['A'] * 18 + ['B'] * 20 + ['A'] * 12 + ['C'] * 12)).to_parquet(tmp_path / 'recordings.parquet')
    (tmp_path / 'splits.csv').write_text('reported_name,scientific_name\nCistothorus palustris,Cistothorus paludicola\n'
                                         'Piaya cayana,Piaya mexicana\nPiaya cayana,Piaya insulana\n')
    run('-m', 'pipeline.name_evidence', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/recordings.parquet',
        f'{tmp_path}/evidence.csv', '--splits', f'{tmp_path}/splits.csv')
    ev = pd.read_csv(tmp_path / 'evidence.csv')
    wren = ev[ev.name == 'Cistothorus palustris'].groupby('birdnet_id').n.sum().to_dict()
    assert wren == {'BN40010': 8, 'BN40009': 9}
    pacific = ev[(ev.name == 'Piaya cayana') & (ev.region == h3.latlng_to_cell(*jalisco, 2))]
    assert dict(zip(pacific.birdnet_id, pacific.n)) == {'BN40021': 6}
    assert set(ev.name) == {'Cistothorus palustris', 'Piaya cayana'}  # only names whose species have recordings
    (tmp_path / 'domestic.csv').write_text('birdnet_id\nBN40032\n')
    run('-m', 'pipeline.gbif_targets', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/t',
        '--effort', 'naturalist', '--name-evidence', f'{tmp_path}/evidence.csv', '--domestic', f'{tmp_path}/domestic.csv',
        '--threads', '1', '--mem', '1GB')
    sp = pd.read_parquet(f'{tmp_path}/t/species_res5.parquet')
    # in parts by observer and by cell: the same counts
    run('-m', 'pipeline.gbif_targets', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/t3',
        '--effort', 'naturalist', '--name-evidence', f'{tmp_path}/evidence.csv', '--domestic', f'{tmp_path}/domestic.csv',
        '--threads', '1', '--mem', '1GB', '--chunks', '3')
    for name in ('species', 'effort'):
        a, b = (pd.read_parquet(f'{tmp_path}/{t}/{name}_res5.parquet') for t in ('t', 't3'))
        by = ['cell', 'week', 'grp'] + (['birdnet_id'] if name == 'species' else [])
        pd.testing.assert_frame_equal(a.sort_values(by).reset_index(drop=True), b.sort_values(by).reset_index(drop=True))
    assert sorted(p.name for p in (tmp_path / 't3').glob('*.parquet')) == sorted(p.name for p in (tmp_path / 't').glob('*.parquet'))
    lat = {c: h3.cell_to_latlng(h3.int_to_str(int(c)))[0] for c in sp.cell.unique()}
    lng = {c: h3.cell_to_latlng(h3.int_to_str(int(c)))[1] for c in sp.cell.unique()}
    sp['north'] = sp.cell.map(lat) > 20
    k = sp.groupby(['birdnet_id', 'north']).k.sum().to_dict()
    assert k.get(('BN40001', True), 0) == 80 and ('BN40001', False) not in k  # eBird + iNat in Europe, none in Kenya
    assert k.get(('BN40002', False), 0) == 80 and ('BN40002', True) not in k  # the gallinule gets its records back
    assert k.get(('BN40003', True), 0) == 80  # by name without a key, and through the old key
    assert 'BN40006' not in set(sp.birdnet_id)  # bulk upload left out
    crows = sp[sp.birdnet_id.isin(['BN40004', 'BN40005'])].assign(lat=lambda d: d.cell.map(lat))
    assert crows[crows.lat > 55].groupby('birdnet_id').k.sum().to_dict() == {'BN40005': 40}  # Sweden: hooded
    assert crows[crows.lat < 45].groupby('birdnet_id').k.sum().to_dict() == {'BN40004': 40}  # Spain: carrion
    warblers = sp[sp.birdnet_id.isin(['BN40007', 'BN40008'])].assign(lat=lambda d: d.cell.map(lat))
    assert warblers[warblers.lat > 30].groupby('birdnet_id').k.sum().to_dict() == {'BN40008': 50}  # New York
    assert warblers[warblers.lat < 30].groupby('birdnet_id').k.sum().to_dict() == {'BN40007': 50}  # Jamaica
    wrens = sp[sp.birdnet_id.isin(['BN40009', 'BN40010'])].assign(lng=lambda d: d.cell.map(lng), lat=lambda d: d.cell.map(lat))
    # Oregon by its evidence, Seattle by the decided region next to it, Ohio stays with the reported name,
    # Medford by its own few recordings although it borders Oregon's region
    assert wrens[(wrens.lng < -100) & (wrens.lat > 44)].groupby('birdnet_id').k.sum().to_dict() == {'BN40010': 80}
    assert wrens[(wrens.lng < -100) & (wrens.lat < 44)].groupby('birdnet_id').k.sum().to_dict() == {'BN40009': 40}
    assert wrens[wrens.lng > -100].groupby('birdnet_id').k.sum().to_dict() == {'BN40009': 40}
    hornbills = sp[sp.birdnet_id.isin(['BN40018', 'BN40019'])]
    assert hornbills.groupby('birdnet_id').k.sum().to_dict() == {'BN40018': 4, 'BN40019': 51}  # atlas: southern
    cuckoos = sp[sp.birdnet_id.isin(['BN40020', 'BN40021'])]
    assert cuckoos.groupby('birdnet_id').k.sum().to_dict() == {'BN40020': 40, 'BN40021': 10}  # recordings decide
    harriers = sp[sp.birdnet_id.isin(['BN40022', 'BN40023'])].assign(lat=lambda d: d.cell.map(lat))
    harriers = harriers.assign(lng=lambda d: d.cell.map(lng))
    assert harriers[(harriers.lat > 50) & (harriers.lng > 0)].groupby('birdnet_id').k.sum().to_dict() == {'BN40022': 80, 'BN40023': 6}
    assert harriers[(harriers.lat > 50) & (harriers.lng < 0)].groupby('birdnet_id').k.sum().to_dict() == {'BN40022': 39, 'BN40023': 25}
    regions = pd.read_parquet(f'{tmp_path}/t/name_regions.parquet')
    scotland = regions[(regions.name == 'Circus cyaneus') & (regions.region == h3.str_to_int(h3.latlng_to_cell(57.0, -4.0, 2)))]
    assert scotland.birdnet_id.tolist() == ['BN40022']  # the region's lumping datasets keep the Hen Harrier
    vireos = sp[sp.birdnet_id.isin(['BN40024', 'BN40025'])]
    assert vireos.groupby('birdnet_id').k.sum().to_dict() == {'BN40024': 40, 'BN40025': 21}
    forktails = sp[sp.birdnet_id.isin(['BN40027', 'BN40028', 'BN40029'])]
    assert forktails.groupby('birdnet_id').k.sum().to_dict() == {'BN40028': 11, 'BN40029': 43}
    ferrets = sp[sp.birdnet_id.isin(['BN40031', 'BN40032'])].assign(north=lambda d: d.cell.map(lat) > 0)
    assert ferrets.groupby(['north', 'birdnet_id']).k.sum().to_dict() == {
        (True, 'BN40031'): 55, (True, 'BN40032'): 17, (False, 'BN40032'): 30}  # polecats, pets; feral ferrets
    bitterns = sp[sp.birdnet_id.isin(['BN40033', 'BN40034'])].assign(north=lambda d: d.cell.map(lat) > 0)
    assert bitterns.groupby(['north', 'birdnet_id']).k.sum().to_dict() == {(True, 'BN40033'): 30, (False, 'BN40034'): 10}
    plovers = sp[sp.birdnet_id.isin(['BN40035', 'BN40036'])].assign(lng=lambda d: d.cell.map(lng))
    assert plovers[plovers.lng > 118].groupby('birdnet_id').k.sum().to_dict() == {'BN40035': 50, 'BN40036': 7}
    admirals = sp[sp.birdnet_id == 'BN40037'].assign(north=lambda d: d.cell.map(lat) > 48)
    assert admirals.groupby('north').k.sum().to_dict() == {False: 26}  # by name and subspecies, none in England
    chiffchaffs = sp[sp.birdnet_id.isin(['BN40013', 'BN40014'])]
    assert chiffchaffs.groupby('birdnet_id').k.sum().to_dict() == {'BN40013': 40, 'BN40014': 20}
    geese = sp[sp.birdnet_id.isin(['BN40011', 'BN40012'])]
    assert geese.groupby('birdnet_id').k.sum().to_dict() == {'BN40012': 41}  # tundra, by the key of rossicus
    flycatchers = sp[sp.birdnet_id.isin(['BN40016', 'BN40017'])]
    assert flycatchers.groupby('birdnet_id').k.sum().to_dict() == {'BN40016': 40}
    e = pd.read_parquet(f'{tmp_path}/t/effort_res5.parquet')
    assert (sp.merge(e, on=['cell', 'week', 'grp']).eval('k <= n')).all()
    # birds from eBird where it has checklists: other datasets' moorhens go, the species eBird leaves out stays
    run('-m', 'pipeline.gbif_targets', f'{tmp_path}/map', f'{tmp_path}/species.csv', f'{tmp_path}/p', '--effort', 'naturalist',
        '--bird-source', 'prefer-ebird', '--min-ebird', '1', '--threads', '1', '--mem', '1GB')
    pk = pd.read_parquet(f'{tmp_path}/p/species_res5.parquet').groupby('birdnet_id').k.sum()
    assert pk['BN40015'] == 10 == sp[sp.birdnet_id == 'BN40015'].k.sum() and pk['BN40001'] < 80
    pe = pd.read_parquet(f'{tmp_path}/p/effort_res5.parquet')
    assert (pd.read_parquet(f'{tmp_path}/p/species_res5.parquet').merge(pe, on=['cell', 'week', 'grp']).eval('k <= n')).all()


def test_parse_reported_name():
    from pipeline.gbif_map import parse_name
    assert parse_name('Corvus corone cornix (Linnaeus, 1758)') == ('Corvus corone', 'cornix')
    assert parse_name('Rhipidura (Sauloprocta) leucophrys') == ('Rhipidura leucophrys', None)
    assert parse_name('Setophaga petechia [aestiva Group]') == ('Setophaga petechia', 'aestiva')
    assert parse_name('Parus major subsp. minor') == ('Parus major', 'minor')
    assert parse_name('Larus argentatus Pontoppidan, 1763') == ('Larus argentatus', None)
    assert parse_name('Anas platyrhynchos x Anas acuta') == (None, None)
    assert parse_name('Corvus') == (None, None)
