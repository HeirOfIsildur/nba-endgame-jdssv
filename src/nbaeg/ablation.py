"""What the rushed-shot curves, the grid and the durations change (revision 1: Reviewer A comments 3 and 4).

Every variant changes one thing in the full estimated game; the two-point rule and the scalar inputs stay as
estimated unless the variant is about them. Outputs (results/):
  ablation_curves.csv      curve ablation: pooled common curve (refitted on all start types), the backcourt or the
                           frontcourt curve for every start type, time-constant curves (each curve's 24-s value from
                           a minimum release time of 1 s); key decisions, when a two replaces a three, and the share of
                           map cells that leave the full model's 90% bootstrap band or change sign
  ablation_grid.csv        grid steps 0.1, 0.2, 0.5 and 1 s (the stored curves read at the same seconds; durations
                           rounded to the coarser grid)
  ablation_durations.csv   random durations: empirical distributions of the foul time (by start type) and of the
                           field-goal rebound delay, and both, beside fixed shifts of the same durations
  uncertainty_sources.csv  the headline quantities: point estimate, 90% bootstrap band, and the range over
                           unidentified parameters, transport assumptions and modelling choices (grids 0.2 and 0.5 s;
                           the 1-s grid is reported separately)
usage: python -m nbaeg.ablation
"""
import json

import numpy as np
import pandas as pd

from .dp import DM, NS_, curves_from_estimates, delays, foul_dists, params_fitted, solve
from .estimate import DT, GRID, RES, SHOOTING, TMAX, TYPES, curve_sample, fit_logit, load, oreb_sample
from .compare import check_mass
from .maps import FT_LEADS, summarize

KEYS = ['up3_BC_3', 'up3_BC_5', 'up3_FC_3', 'up3_FC_5', 'miss_down2_2', 'miss_down2_5', 'miss_down2_8',
        'timeout_down1_max']


def key_numbers(S, dt=DT):
    """Headline decisions from a solved game on any grid step dt (no map summaries needed)."""
    NF, FL, V = S['NF'], S['FL'], S['V']
    n = lambda t: int(round(t / dt))
    foul = lambda t, s: 100 * (NF[n(t), DM - 3, s, 0, 0, 0, 0] - FL[n(t), DM - 3, s, 0, 0, 0, 0])
    ft = lambda t: 100 * (S['FMS'][n(t), DM - 2, 0, 0, 0, 0] - S['FMK'][n(t), DM - 2, 0, 0, 0, 0])
    adv = 100 * (V[1:, DM - 1, 0, 1, 0, 0, 0] - V[1:, DM - 1, 0, 0, 0, 0, 0])
    k = int(np.argmax(adv))
    return dict(up3_BC_3=foul(3, 0), up3_BC_5=foul(5, 0), up3_FC_3=foul(3, 1), up3_FC_5=foul(5, 1),
                miss_down2_2=ft(2), miss_down2_5=ft(5), miss_down2_8=ft(8), timeout_down1_max=adv[k],
                timeout_down1_argmax=(k + 1) * dt)


def two_from(S, down, s):
    """Seconds left from which a two (not a three) is the trailer's best shot (down 1-3, start s, no timeouts),
    scanning up from the buzzer: the first grid time at which the best shot is a two."""
    bk = S['BK'][1:, DM - down, s, 0, 0, 0, 0]
    i = np.flatnonzero(bk == 2)
    return GRID[i[0]] if len(i) else np.nan


# ----------------------------------------------------------------------------- curve ablation
def pooled_curves(C, cv):
    """One rushed-shot curve for every start type: the attempt probability and the success rates of 2s and 3s refitted
    on all start types together (same spline in log a, additive pressure shift). The two-point shares stay by start
    type (the two-point rule is held fixed)."""
    out = dict(cv)
    sh = C[C.shot == 1]
    fits = dict(pshot=fit_logit(C, 'shot', None), f3=fit_logit(sh[sh.fg3 == True], 'made', None),
                f2=fit_logit(sh[sh.fg3 == False], 'made', None))
    for press in (0, 1):
        pr = np.full(len(GRID), press)
        for k, f in fits.items():
            v = f(GRID, pr)
            for name in TYPES:
                out[f'{k}_{name}_{press}'] = v
    return out


def pooled_two_rule(C, cv):
    """One two-point rule for every start type: the share of twos among attempts refitted on all start types (score-
    neutral version, which the rule reads), so a two is available at the same times whatever the start."""
    out = dict(cv)
    sh = C[C.shot == 1].assign(two=(C[C.shot == 1].fg3 == False).astype(int))
    f = fit_logit(sh, 'two', None)
    for press in (0, 1):
        v = f(GRID, np.full(len(GRID), press))
        for name in TYPES:
            out[f'share2_{name}_{press}'] = v
    return out


def substituted(cv, src):
    out = dict(cv)
    for name in TYPES:
        for k in ('pshot', 'f2', 'f3'):
            for press in (0, 1):
                out[f'{k}_{name}_{press}'] = cv[f'{k}_{src}_{press}']
    return out


def constant_curves(cv, u_min=1.0):
    """Each curve at its 24-s value whatever the time used, and no shot before u_min seconds."""
    out = dict(cv)
    early = GRID < u_min - 1e-9
    for name in TYPES:
        for k in ('pshot', 'f2', 'f3'):
            for press in (0, 1):
                v = np.full(len(GRID), cv[f'{k}_{name}_{press}'][-1])
                if k == 'pshot':
                    v[early] = 0.0
                out[f'{k}_{name}_{press}'] = v
    return out


def band_cells(m, boot, ref):
    """Share of foul-map cells (trailer down 1-3, BC and FC, no timeouts, no fouls to give) and free-throw-map cells
    (all leads, no timeouts) whose margin leaves the full model's pointwise 90% bootstrap band, and share whose sign
    differs from the full model's where both margins exceed 0.25 points."""
    out = {}
    for name, sl in (('foul', (slice(None), slice(None), slice(None), 0, 0)), ('ft', (slice(None), slice(None), 0, 0))):
        v, lo, hi, r = m[name][sl], boot[f'{name}_lo'][sl], boot[f'{name}_hi'][sl], ref[name][sl]
        ok = np.isfinite(v) & np.isfinite(lo) & np.isfinite(r)
        out[f'{name}_cells'] = int(ok.sum())
        out[f'{name}_outside_band'] = float(np.mean((v[ok] < lo[ok] - 1e-9) | (v[ok] > hi[ok] + 1e-9)))
        big = ok & (np.abs(v) > 0.25) & (np.abs(r) > 0.25)
        out[f'{name}_filtered_cells'] = int(big.sum())
        out[f'{name}_filtered_flips'] = int(np.sum(big & (v * r < 0)))
        out[f'{name}_sign_change'] = out[f'{name}_filtered_flips'] / big.sum() if big.any() else np.nan
    return out


def curve_ablation(P, sc, cv, boot):
    C = curve_sample(P)
    full_par = params_fitted(sc, cv)
    ref = summarize(solve(full_par), full_par)
    rows = []
    pc = pooled_curves(C, cv)
    for lab, c2 in (('full model (start-type curves)', cv),
                    ('one pooled curve for all start types (refitted)', pc),
                    ('one two-point rule for all start types (refitted)', pooled_two_rule(C, cv)),
                    ('one pooled curve and one two-point rule (refitted)', pooled_two_rule(C, pc)),
                    ('backcourt curve for every start type', substituted(cv, 'BC')),
                    ('frontcourt curve for every start type', substituted(cv, 'FC')),
                    ('time-constant curves (24-s value; attempt probability 0 below 1 s)', constant_curves(cv))):
        par = params_fitted(sc, c2)
        check_mass(par)
        S = solve(par)
        m = summarize(S, par)
        r = dict(variant=lab, **key_numbers(S))
        # timing: when the trailer down 3 shoots (no timeouts, defended) with 12 s left, by start type
        for s, nm in ((0, 'BC'), (1, 'FC')):
            r[f'shot_after_down3_12s_{nm}'] = S['BT'][120, DM - 3, s, 0, 0, 0, 0] * DT
            r[f'shot_type_down3_12s_{nm}'] = int(S['BK'][120, DM - 3, s, 0, 0, 0, 0])
        for down in (1, 2, 3):
            r[f'two_from_down{down}_BC'] = two_from(S, down, 0)
            r[f'two_from_down{down}_LIVE'] = two_from(S, down, 2)
        r.update(band_cells(m, boot, ref))
        rows.append(r)
        print('curves:', lab, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- grid
def params_grid(sc, cv, dt):
    """The fitted game on a grid of step dt (a multiple of 0.1 s): the stored curves are read at the same seconds
    ((j + 1) dt for step j) and every duration is rounded to the new grid."""
    k = int(round(dt / DT))
    assert abs(k * DT - dt) < 1e-9 and int(round(TMAX / dt)) * k == len(GRID)
    par = params_fitted(sc, cv)
    for key in ('M2', 'M3', 'X2', 'X3', 'NONE', 'ALLOW2'):
        par[key] = np.ascontiguousarray(par[key][:, k - 1::k])
    st = lambda x: max(1, int(round(x / dt)))
    par['FE'] = np.array([st(sc[f'foul_el_{t}']) for t in TYPES] + [st(sc['foul_el_FC'])] * 2, np.int64)
    par['C_TO'], par['RT'], par['SC'] = st(sc['to_cost_live']), st(sc['reb_time']), st(14.0)
    par['RTO'] = np.array([st(sc['reb_time_ft_ord'])], np.int64)
    par['RTD'] = np.array([st(sc['reb_time_ft'])], np.int64)
    return par


def map_margins(S, dt):
    """Foul margins (trailer down 1-3, BC and FC, no timeouts or fouls to give) and free-throw margins (all leads, no
    timeouts) at every grid time, in points; keyed by (kind, lead, start, time in tenths)."""
    out = {}
    N = S['V'].shape[0] - 1
    for n in range(1, N + 1):
        tt = int(round(n * dt * 10))
        for l in (1, 2, 3):
            for s in (0, 1):
                v = 100 * (S['NF'][n, DM - l, s, 0, 0, 0, 0] - S['FL'][n, DM - l, s, 0, 0, 0, 0])
                if np.isfinite(v):
                    out[('foul', l, s, tt)] = v
        for ld in FT_LEADS:
            out[('ft', ld, 0, tt)] = 100 * (S['FMS'][n, DM + ld, 0, 0, 0, 0] - S['FMK'][n, DM + ld, 0, 0, 0, 0])
    return out


def grid_table(sc, cv):
    """Key decisions on each grid, the share of map cells (at times on both grids) whose sign differs from the
    0.1-s grid where both margins exceed 0.25 points, the first such foul cell, and the 0.1-s game with only the
    deliberate-miss rebound delay rounded to 1 s (as on the 1-s grid)."""
    rows = []
    base = None
    for dt in (0.1, 0.2, 0.5, 1.0):
        par = params_grid(sc, cv, dt)
        S = solve(par)
        r = dict(grid_s=dt, variant='grid', foul_steps_BC=int(par['FE'][0]), foul_steps_FC=int(par['FE'][1]),
                 reb_steps=int(par['RT']), **key_numbers(S, dt))
        r['foul_BC_s_rounded'] = par['FE'][0] * dt
        r['foul_FC_s_rounded'] = par['FE'][1] * dt
        mm = map_margins(S, dt)
        if base is None:
            base = mm
        common = [k for k in mm if k in base]
        big = [k for k in common if abs(mm[k]) > 0.25 and abs(base[k]) > 0.25]
        flips = sorted(k for k in big if np.sign(mm[k]) != np.sign(base[k]))
        r['cells_common'] = len(common)
        r['strict_flips'] = sum(mm[k] * base[k] < 0 for k in common)
        r['filtered_cells'] = len(big)
        r['sign_changes'] = len(flips)
        r['sign_change_share'] = len(flips) / len(big) if big else np.nan
        fl = [k for k in flips if k[0] == 'foul']
        r['first_foul_flip'] = (f'up {fl[0][1]}, {"BC" if fl[0][2] == 0 else "FC"}, {fl[0][3] / 10:.1f} s: '
                                f'{base[fl[0]]:+.2f} -> {mm[fl[0]]:+.2f}') if fl else ''
        rows.append(r)
        print('grid:', dt, flush=True)
    par = params_fitted(sc, cv, reb_time_ft=1.0)
    rows.append(dict(grid_s=0.1, variant='deliberate-miss rebound delay 1 s only (as on the 1-s grid)',
                     **key_numbers(solve(par))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- durations
def foul_time_samples(P):
    """Deliberate-foul times by start type, as in estimate.py (Q4/OT phases with <= 24 s left and a non-zero lead in
    which the defence fouls without a shot; time from the start of the phase, or the offence's timeout, to the
    foul), clipped at 6 s."""
    Q = P[(P.period >= 4) & (P.t0 <= TMAX) & (P.lead0 != 0)]
    fl = Q[((Q.action == 'foul') & ~Q.foul_type.isin(SHOOTING)) | (Q.sideouts > 0)].copy()
    fl['t_foul'] = np.where(fl.sideouts > 0, fl.t_side, fl.t_act)
    fl['frm'] = np.where(fl.to_O > 0, fl.t_to_O, fl.t0)
    fl = fl[fl.t_foul <= fl.frm]
    el = (fl.frm - fl.t_foul).clip(0, 6)
    masks = {'BC': fl.start.isin(['fg', 'ft']) & (fl.to_O == 0), 'FC': fl.to_O > 0,
             'LIVE': fl.start.isin(['dreb', 'tov']) & (fl.to_O == 0), 'OREB': (fl.start == 'oreb') & (fl.to_O == 0)}
    return {k: el[m].values for k, m in masks.items()}


def empirical(x):
    u, c = np.unique(np.round(np.asarray(x, float), 1), return_counts=True)
    return u, c / c.sum()


def durations_table(P, sc, cv):
    fts = foul_time_samples(P)
    # Sensitivity to the operational duration groups. Preserve post-timeout starts as FC.
    live = foul_time_samples(P[~P.reb_team])
    team = foul_time_samples(P[P.reb_team])
    restart = {**live, 'BC': np.r_[live['BC'], team['LIVE']],
               'FC': np.r_[live['FC'], team['FC'], team['OREB']]}
    restricted = foul_time_samples(P[(P.lead0 == -3) & (P.ftg_D == 0)])
    for k, v in fts.items():
        assert abs(v.mean() - sc[f'foul_el_{k}']) < 1e-9, k          # the same sample as the point estimate
    O = oreb_sample(P)
    rb = O.reb_time.clip(0, 5).values
    assert abs(rb.mean() - sc['reb_time']) < 1e-9
    fdist = {k: empirical(v) for k, v in fts.items()}
    rdist = empirical(rb)
    fe = {f'foul_el_{t}': sc[f'foul_el_{t}'] for t in TYPES}
    variants = [
        ('fixed durations (main analysis)', {}),
        ('foul time: team rebounds as inbounds', {f'foul_el_{k}': v.mean() for k, v in restart.items()}),
        ('foul time: empirical distribution by start type', dict(foul_el_dist=fdist)),
        ('field-goal rebound delay: empirical distribution', dict(reb_time_dist=rdist)),
        ('both distributions', dict(foul_el_dist=fdist, reb_time_dist=rdist)),
        ('fouls take 0.5 s longer (fixed)', {k: v + 0.5 for k, v in fe.items()}),
        ('fouls take 0.5 s less (fixed)', {k: max(0.3, v - 0.5) for k, v in fe.items()}),
        ('field-goal rebound 0.5 s later (fixed)', dict(reb_time=sc['reb_time'] + 0.5)),
        ('field-goal rebound 0.5 s sooner (fixed)', dict(reb_time=sc['reb_time'] - 0.5)),
        ('timeout from a live ball takes 0.3 s longer (fixed)', dict(to_cost_live=sc['to_cost_live'] + 0.3)),
    ]
    rows = []
    for lab, over in variants:
        par = params_fitted(sc, cv, **over)
        check_mass(par)
        rows.append(dict(variant=lab, **key_numbers(solve(par))))
        print('durations:', lab, flush=True)
    summ = dict(team_rebound_counts={k: len(v) for k, v in team.items()},
                restart_means={k: float(v.mean()) for k, v in restart.items()},
                down_three_no_foul_to_give={k: [len(v), float(v.mean())] for k, v in restricted.items()},
                foul_time_sd={k: float(np.std(v)) for k, v in fts.items()},
                foul_time_n={k: int(len(v)) for k, v in fts.items()},
                reb_delay_sd=float(np.std(rb)), reb_delay_n=int(len(rb)),
                foul_time_support_points={k: int(len(d[0])) for k, d in fdist.items()})
    return pd.DataFrame(rows), summ


# ----------------------------------------------------------------------------- sources of uncertainty
GROUPS = {
    'unidentified parameter': ['beats a committed foul', 'identification', 'mixture-corrected'],
    'transport': ['2000-01 to 2016-17 only', '2017-18 to 2025-26 only', 'down-3 trips only', 'score-neutral'],
    'modelling choice': ['fouls take 0.5 s', 'two-point threshold', 'no shot-clock reset', 'as live rebounds',
                         'live rebounds only',
                         'previous treatment', 'FT rebound delay', 'one FT rebound time'],
}
SENS_COLS = {'up3_BC_3': 'foul_up3_BC_3', 'up3_FC_3': 'foul_up3_FC_3', 'miss_down2_2': 'ft_down2_2',
             'miss_down2_5': 'ft_down2_5', 'timeout_down1_max': 'timeout_value_down1_max'}


def uncertainty_table(boot, grid, dur):
    # The two fixed foul-time shifts are already in sensitivity.csv.
    extra = dur.iloc[1:]
    extra = extra[~extra.variant.str.startswith('fouls take 0.5 s')]
    sens = pd.read_csv(RES / 'sensitivity.csv')
    main = sens.iloc[0]
    i = lambda t: int(round(t / DT)) - 1
    j = FT_LEADS.index(-2)
    band = {'up3_BC_3': (boot['foul_lo'][i(3), 2, 0, 0, 0], boot['foul_hi'][i(3), 2, 0, 0, 0]),
            'up3_FC_3': (boot['foul_lo'][i(3), 2, 1, 0, 0], boot['foul_hi'][i(3), 2, 1, 0, 0]),
            'miss_down2_2': (boot['ft_lo'][i(2), j, 0, 0], boot['ft_hi'][i(2), j, 0, 0]),
            'miss_down2_5': (boot['ft_lo'][i(5), j, 0, 0], boot['ft_hi'][i(5), j, 0, 0]),
            'timeout_down1_max': (np.nan, np.nan)}
    adv_k = int(np.argmax(np.load(RES / 'maps_fitted.npz')['adv'][:, 1, 0]))   # the point estimate's maximum (2.7 s)
    band['timeout_down1_max'] = (boot['adv_lo'][adv_k, 1, 0], boot['adv_hi'][adv_k, 1, 0])
    rows = []
    for q, col in SENS_COLS.items():
        r = dict(quantity=q, point=main[col], band_lo=band[q][0], band_hi=band[q][1])
        for g, pats in GROUPS.items():
            sel = sens[sens.variant.apply(lambda v: any(p in v for p in pats))]
            vals = sel[col].values
            if g == 'modelling choice':
                # grids 0.2 and 0.5 s (the 1-s grid, Kenter's resolution, is reported separately)
                vals = np.concatenate([vals, grid[grid.grid_s.isin([0.2, 0.5]) & (grid.variant == 'grid')][q].values,
                                       extra[q].values])
            r[f'{g}: min'] = np.nanmin(vals)
            r[f'{g}: max'] = np.nanmax(vals)
            r[f'{g}: n'] = int(np.isfinite(vals).sum())
        rows.append(r)
    used = set()
    for pats in GROUPS.values():
        used |= {v for v in sens.variant if any(p in v for p in pats)}
    rest = [v for v in sens.variant[1:] if v not in used]
    groups = {g: [v for v in sens.variant if any(p in v for p in pats)] for g, pats in GROUPS.items()}
    groups['modelling choice'] += ['grid 0.2 s', 'grid 0.5 s'] + extra.variant.tolist()
    return pd.DataFrame(rows), rest, groups


def main():
    sc = json.load(open(RES / 'params_fitted.json'))
    z = np.load(RES / 'curves_fitted.npz')
    cv = {k: z[k] for k in z.files}
    boot = np.load(RES / 'boot_summary.npz')
    P, _ = load()
    cur = curve_ablation(P, sc, cv, boot)
    grid = grid_table(sc, cv)
    dur, summ = durations_table(P, sc, cv)
    unc, rest, groups = uncertainty_table(boot, grid, dur)
    for k, df in (('ablation_curves', cur), ('ablation_grid', grid), ('ablation_durations', dur),
                  ('uncertainty_sources', unc)):
        df.to_csv(RES / f'{k}.csv', index=False, float_format='%.4f')
        print(f'== {k}')
        print(df.round(3).to_string(index=False))
    json.dump(dict(summ, uncertainty_groups=groups, sensitivity_rows_not_grouped=rest), open(RES / 'ablation_notes.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print('sensitivity rows not in the uncertainty groups (sampling bounds or input definitions):', rest)


if __name__ == '__main__':
    main()
