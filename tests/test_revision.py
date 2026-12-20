"""Regression checks for the denominators and the held-out comparison."""
import numpy as np
import pandas as pd

from nbaeg import ablation, compare, sensitivity
from nbaeg.estimate import RES


def test_cutoff_excludes_near_ties_and_unavailable_actions():
    v, ref, boot = {}, {}, {}
    for key, ndim in [('foul', 5), ('ft', 4)]:
        shape = (5,) + (1,) * (ndim - 1)
        v[key] = np.array([1., -1., 0.25, 0.5, np.nan]).reshape(shape)
        ref[key] = np.array([-1., -2., -1., -0.1, -1.]).reshape(shape)
        boot[key + '_lo'] = np.full(shape, -3.)
        boot[key + '_hi'] = np.full(shape, 3.)
    row = ablation.band_cells(v, boot, ref)
    for k in v:
        assert row[k + '_cells'] == 4
        assert row[k + '_filtered_cells'] == 2
        assert row[k + '_sign_change'] == 0.5


def test_grid_counts():
    grid = pd.read_csv(RES / 'ablation_grid.csv').set_index('grid_s')
    for dt, counts in [(0.2, [1266, 8, 1188, 1]), (0.5, [507, 4, 476, 0]), (1., [252, 11, 230, 4])]:
        row = grid.loc[dt]
        assert list(row[['cells_common', 'strict_flips', 'filtered_cells', 'sign_changes']]) == counts
        assert abs(row.sign_change_share - counts[3] / counts[2]) < 0.00005


def test_holdout_refits_on_opposite_seasons(monkeypatch):
    seasons = pd.DataFrame({'season': range(2000, 2026)})

    def fake_fit(p, f):
        assert p.equals(f)
        return set(p.season), None

    monkeypatch.setattr(sensitivity, 'estimate', fake_fit)
    monkeypatch.setattr(sensitivity, 'params_fitted', lambda train, _: train)
    held = []
    for train, test, fitted in sensitivity.season_folds(seasons, seasons):
        assert len(fitted) == 13 and fitted.isdisjoint(test)
        assert set(train) == fitted.intersection(range(2006, 2026))
        held.extend(test)
    assert sorted(held) == list(range(2006, 2026))


def test_paired_errors_cluster_by_game(monkeypatch):
    # Both phases of a game must have the same weight. Each game's mean loss difference is zero.
    sample = pd.DataFrame({'gameId': np.repeat(np.arange(20), 2), 'fouled': 0, 't_dec': 3.,
                           'won_ot': [0., 1.] * 20, 'pred_estimated': 1., 'pred_league-average': 0.})
    sample.loc[40] = [20, 1, 1., 0., np.nan, 0.]
    monkeypatch.setattr(compare, 'action_predictions', lambda *args: sample)
    table, _ = compare.actions(None, None, held_out=True, B=200)
    row = table.iloc[0]
    assert row.n_phases == 40 and row.n_games == 20
    assert row.mse_difference == row.mse_difference_lo == row.mse_difference_hi == 0
