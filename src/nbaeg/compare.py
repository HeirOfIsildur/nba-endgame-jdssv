"""Comparison with earlier end-game models: Annis (2006), Kenter (2015), McFarlane (2019).

The league-average model ("hand-set" in the code, `dp.params_hand`) is this game with fixed league-average inputs of
the kind Annis and Kenter use; the estimated model is the main analysis. Outputs (results/):
  compare_annis.csv        Annis (2006), Eqs. (1)-(2), his inputs (reproducing 0.9588 and the bound 0.8661), then
                           his inputs replaced cumulatively by this paper's estimates
  compare_scenarios.csv    common scenarios in this game for both input sets, with the 90% bootstrap bands stored by
                           the map summaries: S1 leader up 3 against a trailer with the ball (BC, FC); S2 trailer down 3
                           without the ball; S3 last free throw down 2 (also with Kenter's free-throw rebound rate);
                           the value of holding a timeout
  compare_option.csv       Kenter's quantity: the leader's gain from being allowed to foul when ahead (full game
                           against the game in which a leading defence cannot foul), leads 3-5;
  compare_option_max.csv   its largest value over every grid time from 3 to 24 s, and when
  compare_factorial.csv    2^3 attribution of the league-average -> estimated change: shot curves with two-point
                           availability (league-average make and miss probabilities per attempt, rescaled to the
                           game's attempt mass), deliberate-miss rebound rate, foul times (the other inputs estimated)
  compare_worked.csv       the worked example, S1 at 3 s: branches, probabilities and continuation values
  compare_performance.csv  mean squared error on the 18,372 Q4 phases from 2006-07 used in Section 7 and on
                           held-out seasons: estimated and league-average models, lookup table, constant
  compare_actions.csv      action-level calibration: leaders up 3 who fouled at once or defended (phases), predicted
                           (estimated and league-average models) against observed win rates, with game-clustered
                           bootstrap intervals for the observed rate and for observed minus predicted
  compare_actions_holdout.csv  opposite-parity fits, paired squared errors and fixed-prediction cluster intervals
  compare_actions_start.csv  same held-out phases and paired weights split by start
  compare_completed_fouls.csv  retrospective two-shot diagnostic at the recorded foul clock
usage: python -m nbaeg.compare
"""
import json

import numpy as np
import pandas as pd

from .dp import DM, NS_, ix, params_fitted, params_hand, solve
from .estimate import GRID, RES, load
from .maps import FT_LEADS, summarize
from .observed import era, leader_phases
from .sensitivity import outcome_frame, predict, season_folds

TIMES = (3.0, 5.0, 8.0, 12.0, 18.0)
SNAME = {0: 'BC', 1: 'FC'}


# ----------------------------------------------------------------------------- Annis (2006)
def annis(pFT, pOR, pTI, pD3, pNS, pDR, p3pt, pOR_fg=None):
    """Annis (2006), Eq. (1) (defence fouls at once: p_nF) and Eq. (2) (upper bound for defending: p_F), as in the
    paper's R code. Annis uses one offensive-rebound rate pOR for the missed free throw in (1) and the missed three in
    (2); pOR_fg separates the two (None = Annis's single rate)."""
    pOR_fg = pOR if pOR_fg is None else pOR_fg
    p_nF = pFT * (0.5 * pOR * pTI + (1 - pOR * pTI)) + (1 - pFT) * (0.5 * pOR * pD3 + (1 - pOR * pD3))
    p_foul = 1 - pOR_fg - pDR
    assert p_foul >= -1e-12
    p_F = pNS + 0.5 * p3pt + (1 - pNS - p3pt) * (pOR_fg * (0.5 * pD3 + (1 - pD3)) + pDR + p_foul * p_nF)
    return p_nF, p_F


def annis_table(sc, par):
    pub = dict(pFT=0.75, pOR=0.15, pTI=0.7, pD3=0.1, pNS=0.1, pDR=0.7, p3pt=0.25)
    rows = []

    def add(step, inp, t=np.nan):
        nF, F = annis(**inp)
        rows.append(dict(step=step, t=t, **inp, p_nF=nF, p_F_bound=F, foul_gain_pp=100 * (nF - F)))

    add('published inputs (Annis 2006, pp. 5-6)', pub)
    x = dict(pub, pOR=sc['rho_dm'], pOR_fg=pub['pOR'])
    add('free-throw rebound in Eq. (1) = estimated deliberate-miss rate', x)
    x = dict(x, pFT=sc['q'])
    add('+ free-throw percentage = estimated q', x)
    x = dict(x, pOR_fg=sc['rho_fg'], pDR=1 - sc['rho_fg'])
    add('+ rebound after a missed three = estimated rho_FG (no foul on the rebound)', x)
    add('alternative: keep 0.15 foul risk on the rebound, split the other 0.85 by estimated rho_FG',
        dict(x, pOR_fg=0.85 * sc['rho_fg'], pDR=0.85 * (1 - sc['rho_fg'])))
    # Annis has no clock: plug in the estimated outcome of a backcourt possession that uses all t seconds
    for t in (3.0, 5.0, 8.0):
        i = ix(t) - 1
        p3 = par['M3'][0, i]
        pns = par['NONE'][0, i] + par['p_tov']
        add('+ made three and no shot from the backcourt curve, all t seconds used', dict(x, p3pt=p3, pNS=pns), t)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- scenarios in this game
def margins(S, m, boot=None):
    """S1, S2, S3 and timeout values from one solved game (m = its map summaries); bands from boot if given."""
    rows = []
    V, NF, FL = S['V'], S['NF'], S['FL']
    for s in (0, 1):
        for t in TIMES:
            n, i = ix(t), ix(t) - 1
            r = dict(scenario='S1', start=SNAME[s], t=t, quantity='leader gain from fouling (pp)',
                     value=m['foul'][i, 2, s, 0, 0], leader_wp_defend=1 - NF[n, DM - 3, s, 0, 0, 0, 0],
                     leader_wp_foul=1 - FL[n, DM - 3, s, 0, 0, 0, 0])
            if boot is not None:
                r.update(lo=boot['foul_lo'][i, 2, s, 0, 0], hi=boot['foul_hi'][i, 2, s, 0, 0])
            rows.append(r)
    for t in (5.0, 10.0, 15.0, 24.0):
        n = ix(t)
        rows.append(dict(scenario='S2', start='BC', t=t, quantity='trailing defence gain from fouling (pp)',
                         value=100 * (NF[n, DM + 3, 0, 0, 0, 0, 0] - FL[n, DM + 3, 0, 0, 0, 0, 0])))
    j = FT_LEADS.index(-2)
    for t in (2.0, 5.0, 8.0, 12.0):
        i = ix(t) - 1
        r = dict(scenario='S3', start='FT', t=t, quantity='gain from missing the last FT, down 2 (pp)',
                 value=m['ft'][i, j, 0, 0])
        if boot is not None:
            r.update(lo=boot['ft_lo'][i, j, 0, 0], hi=boot['ft_hi'][i, j, 0, 0])
        rows.append(r)
    for l in (1, 2, 3):
        a = m['adv'][:, l, 0]
        k = int(np.nanargmax(a))
        r = dict(scenario='timeout', start='BC', t=GRID[k], quantity=f'largest value of a timeout, down {l} (pp)',
                 value=a[k])
        if boot is not None:
            r.update(lo=boot['adv_lo'][k, l, 0], hi=boot['adv_hi'][k, l, 0])
        rows.append(r)
    return rows


def scenarios(sc):
    boot = np.load(RES / 'boot_summary.npz')
    out = []
    for model, par in (('estimated', params_fitted()), ('league-average', params_hand())):
        S = solve(par)
        m = summarize(S, par)
        for r in margins(S, m, boot if model == 'estimated' else None):
            out.append(dict(model=model, **r))
    # S3 under Kenter's (2015, p. 2) assumption: a missed (second) free throw is rebounded at half the offensive
    # rebound rate, 0.5 x 27% (NBA), whether or not the miss is deliberate
    par = params_fitted(rho_dm=0.135, rho_ft=0.135)
    S = solve(par)
    m = summarize(S, par)
    for r in margins(S, m):
        if r['scenario'] == 'S3':
            out.append(dict(model='estimated, free-throw rebound 0.135 (Kenter)', **r))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- Kenter's option value
def option_scan():
    """Largest value of the leader's option to foul (up 3-5, BC and FC) over every grid time 3-24 s, and its time."""
    rows = []
    for model, mk in (('estimated', params_fitted), ('league-average', params_hand)):
        full = solve(mk())['V']
        par = mk()
        par['foul_lead'] = False
        no = solve(par)['V']
        sel = GRID >= 3 - 1e-9
        for lead in (3, 4, 5):
            for s in (0, 1):
                ov = 100 * (no[1:, DM - lead, s, 0, 0, 0, 0] - full[1:, DM - lead, s, 0, 0, 0, 0])[sel]
                k = int(np.argmax(ov))
                rows.append(dict(model=model, lead=lead, start=SNAME[s], max_3_24=ov[k], at_s=GRID[sel][k]))
    return pd.DataFrame(rows)


def option_value():
    rows = []
    for model, mk in (('estimated', params_fitted), ('league-average', params_hand)):
        full = solve(mk())['V']
        par = mk()
        par['foul_lead'] = False
        nolead = solve(par)['V']
        for lead in (3, 4, 5):
            for s in (0, 1):
                for t in (3.0, 5.0, 8.0, 12.0, 18.0, 24.0):
                    n = ix(t)
                    v_full = 1 - full[n, DM - lead, s, 0, 0, 0, 0]
                    v_no = 1 - nolead[n, DM - lead, s, 0, 0, 0, 0]
                    rows.append(dict(model=model, lead=lead, start=SNAME[s], t=t, leader_wp_full=v_full,
                                     leader_wp_no_leader_foul=v_no, option_value_pp=100 * (v_full - v_no)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- attribution factorial
def check_mass(par, tol=1e-9):
    """Every shot outcome (made, missed, no shot, shooting foul, turnover) must sum to one at every start and time."""
    for k in ('2', '3'):
        tot = par['M' + k] + par['X' + k] + par['NONE'] + par['p_sf'] + par['p_tov']
        assert np.abs(tot - 1).max() < tol, f'outcome probabilities of {k}-point shots sum to {tot.min()}..{tot.max()}'


def hand_curves_in(par, hand):
    """The league-average shot curves and two-point availability in a game with other shooting-foul and turnover rates:
    the league-average make and miss probabilities per attempt, rescaled to the attempt mass the game leaves
    (1 - p_sf - p_tov), so that the outcome probabilities still sum to one."""
    out = dict(par)
    scale = (1 - par['p_sf'] - par['p_tov']) / (1 - hand['p_sf'] - hand['p_tov'])
    for k in ('M2', 'M3', 'X2', 'X3'):
        out[k] = hand[k] * scale
    out['NONE'] = hand['NONE'] * scale
    out['ALLOW2'] = hand['ALLOW2']
    check_mass(out)
    return out


def factorial():
    fit, hand = params_fitted(), params_hand()
    rows = []
    for c in (0, 1):
        for r in (0, 1):
            for f in (0, 1):
                par = dict(fit)
                if c:
                    par = hand_curves_in(par, hand)
                if r:
                    par['rho_dm'] = hand['rho_dm']
                if f:
                    par['FE'] = hand['FE']
                check_mass(par)
                m = summarize(solve(par), par)
                rows.append(dict(curves='league-average' if c else 'estimated',
                                 rho_dm='league-average' if r else 'estimated',
                                 foul_time='league-average' if f else 'estimated', **keys(m)))
    m = summarize(solve(hand), hand)
    rows.append(dict(curves='league-average model', rho_dm='(all inputs)', foul_time='', **keys(m)))
    return pd.DataFrame(rows)


def keys(m):
    i = lambda t: ix(t) - 1
    j = FT_LEADS.index(-2)
    return dict(up3_BC_3=m['foul'][i(3), 2, 0, 0, 0], up3_BC_5=m['foul'][i(5), 2, 0, 0, 0],
                up3_FC_3=m['foul'][i(3), 2, 1, 0, 0], up3_FC_5=m['foul'][i(5), 2, 1, 0, 0],
                miss_down2_2=m['ft'][i(2), j, 0, 0], miss_down2_5=m['ft'][i(5), j, 0, 0],
                miss_down2_8=m['ft'][i(8), j, 0, 0], timeout_down1_max=np.nanmax(m['adv'][:, 1, 0]))


# ----------------------------------------------------------------------------- worked example
def worked(t=3.0):
    """Leader up 3, the trailer has the ball with t seconds left, no timeouts, no fouls to give (estimated model):
    the leader's two options and the trailer's best reply, with the branch probabilities and continuation values
    (all as the trailer's win probability)."""
    par = params_fitted()
    S = solve(par)
    V, F, NF, FL = S['V'], S['F'], S['NF'], S['FL']
    n, d, di = ix(t), -3, DM - 3
    rows = []
    for s in (0, 1):
        k, tau = int(S['BK'][n, di, s, 0, 0, 0, 0]), int(S['BT'][n, di, s, 0, 0, 0, 0])
        cs, t1, n2 = s, tau - 1, n - tau
        pm = par['M3' if k == 3 else 'M2'][cs, t1]
        px = par['X3' if k == 3 else 'X2'][cs, t1]
        plost = par['p_tov'] + par['NONE'][cs, t1]
        term = lambda x: 1.0 if x > 0 else (0.0 if x < 0 else 0.5)
        v_mk = term(d + k) if n2 <= 0 else 1 - V[n2, DM - (d + k), 0, 0, 0, 0, 0]
        v_sf = F[k, max(n2, 0), di, 0, 0, 0, 0]
        v_lost = term(d) if n2 <= 0 else 1 - V[n2, DM - d, 2, 0, 0, 0, 0]
        v_ms = (NF[n, di, s, 0, 0, 0, 0] - plost * v_lost - par['p_sf'] * v_sf - pm * v_mk) / px
        nf = n - int(par['FE'][s])
        p3 = par['p_sf3']
        base = dict(start=SNAME[s], t=t, shot_k=k, shot_after_s=tau * 0.1, curve_value=pm,
                    m3_BC=par['M3'][0, ix(t) - 1], m3_FC=par['M3'][1, ix(t) - 1])
        rows += [dict(base, branch='defend: made shot', prob=pm, value=v_mk),
                 dict(base, branch='defend: missed shot', prob=px, value=v_ms),
                 dict(base, branch='defend: shooting foul', prob=par['p_sf'], value=v_sf),
                 dict(base, branch='defend: turnover or no shot', prob=plost, value=v_lost),
                 dict(base, branch='defend: total', prob=1.0, value=NF[n, di, s, 0, 0, 0, 0]),
                 dict(base, branch='foul: two free throws', prob=1 - p3, value=F[2, nf, di, 0, 0, 0, 0],
                      foul_after_s=par['FE'][s] * 0.1),
                 dict(base, branch='foul: three free throws', prob=p3, value=F[3, nf, di, 0, 0, 0, 0]),
                 dict(base, branch='foul: total', prob=1.0, value=FL[n, di, s, 0, 0, 0, 0]),
                 dict(base, branch='leader gain from fouling (pp)', prob=np.nan,
                      value=100 * (NF[n, di, s, 0, 0, 0, 0] - FL[n, di, s, 0, 0, 0, 0]))]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- performance
def performance(P):
    seasons = np.arange(2006, 2026)
    Q = outcome_frame(P, seasons)
    V = {'estimated': solve(params_fitted())['V'], 'league-average': solve(params_hand())['V']}
    rows = []
    for name, v in V.items():
        p = predict(v, Q)
        rows.append(dict(model=name, sample='2006-07 to 2025-26 (in sample)', n=len(Q), brier=np.mean((p - Q.won) ** 2),
                         mean_pred=p.mean(), mean_obs=Q.won.mean()))
    table = Q.groupby(['lead0', 'tb'], observed=True).won.transform('mean')
    rows.append(dict(model='lookup table (lead x 3-s bin)', sample='2006-07 to 2025-26 (in sample)', n=len(Q),
                     brier=np.mean((table - Q.won) ** 2), mean_pred=table.mean(), mean_obs=Q.won.mean()))
    rows.append(dict(model='constant', sample='2006-07 to 2025-26 (in sample)', n=len(Q),
                     brier=np.mean((Q.won.mean() - Q.won) ** 2), mean_pred=Q.won.mean(), mean_obs=Q.won.mean()))
    # held-out seasons: the estimated model and the table are refitted on the other parity (calib_holdout.csv);
    # the league-average model has nothing to fit, so its score on each half is out of sample by construction
    ho = pd.read_csv(RES / 'calib_holdout.csv')
    for _, r in ho.iterrows():
        test = seasons[seasons % 2 == (1 if r.train == 'even seasons' else 0)]
        Qt = outcome_frame(P, test)
        p = predict(V['league-average'], Qt)
        lab = 'odd seasons (held out)' if r.train == 'even seasons' else 'even seasons (held out)'
        rows += [dict(model='estimated', sample=lab, n=int(r.n_test), brier=r.brier_model),
                 dict(model='league-average', sample=lab, n=len(Qt), brier=np.mean((p - Qt.won) ** 2)),
                 dict(model='lookup table (lead x 3-s bin)', sample=lab, n=int(r.n_test), brier=r.brier_table),
                 dict(model='constant', sample=lab, n=int(r.n_test), brier=r.brier_const)]
    return pd.DataFrame(rows)


def action_prediction(L, par):
    """Leader probabilities at decision time and, for completed fouls, at the recorded time."""
    n = np.clip(np.round(L.t_dec / 0.1).astype(int), 1, ix(24)).values
    b = np.minimum(L.tol_D, 2).values
    ga = L.ftg_O.values
    s = L.s.values
    S = solve(par)
    nf = 1 - S['NF'][n, DM - 3, s, 0, b, ga, 0]
    fl = 1 - S['FL'][n, DM - 3, s, 0, b, ga, 0]
    # Post-event diagnostic, never used to choose the action or select the common sample.
    # Only for a logged non-shooting foul with no previous side-out and time remaining.
    completed = L.fouled.eq(1) & L.sideouts.eq(0) & L.action.eq('foul') & (L.t_act > 0)
    recorded = np.rint(L.t_act.where(completed, 0).to_numpy() / 0.1).astype(int)
    two = 1 - S['F'][2, recorded, DM - 3, 0, b, ga, 0]
    return np.where(L.fouled == 1, fl, nf), np.where(completed, two, np.nan)


def action_predictions(P, F, held_out):
    """Use a common sample within each comparison, with no full-sample filtering of held-out games."""
    Q = P[(P.period == 4) & (P.t0 <= 24) & (P.action != 'other')].copy()
    Q['era'] = era(Q.season)
    L = leader_phases(Q)
    L = L[(L.lead == 3) & (L.t_dec >= 0.1)].copy()
    L['won_ot'] = np.where(L.ot_after == 1, 0.5, 1 - L.O_won)
    L['pred_league-average'], L['two_league-average'] = action_prediction(L, params_hand())
    if held_out:
        parts = []
        for train, test, par in season_folds(P, F):
            fold = L[L.season.isin(test)].copy()
            assert not fold.season.isin(train).any()
            fold['pred_estimated'], fold['two_estimated'] = action_prediction(fold, par)
            parts.append(fold)
        L = pd.concat(parts, verify_integrity=True).loc[L.index]
    else:
        L['pred_estimated'], L['two_estimated'] = action_prediction(L, params_fitted())
    return L


def actions(P, F, held_out=False, B=2000, seed=2027):
    """Cluster by game, pairing the two predictions on each phase. Predictions stay fixed in resampling."""
    L = action_predictions(P, F, held_out)
    L = L[L['pred_estimated'].notna() & L['pred_league-average'].notna()].copy()
    return action_scores(L, B, seed), L


def action_scores(L, B=2000, seed=2027, by_start=False):
    L = L.assign(tb=pd.cut(L.t_dec, [0, 6, 12, 24]))
    games = np.sort(L.gameId.unique())
    W = np.random.default_rng(seed).poisson(1.0, (B, len(games))).astype(float)
    gi = pd.Series(np.arange(len(games)), index=games)
    rows = []
    if by_start:
        groups = [('BC', L[L.s == 0]), ('FC', L[L.s == 1])]
    else:
        groups = [('all', L)] + [(str(k), x) for k, x in L.groupby('tb', observed=True)] + [('(6, 24]', L[L.t_dec > 6])]
    for key, g in groups:
        for act, h in g.groupby('fouled'):
            w = W[:, gi[h.gameId].values]
            r = dict(t_bin=key, action='foul' if act == 1 else 'defend', n_phases=len(h), n_games=h.gameId.nunique(),
                     n_won=int((h.won_ot == 1).sum()), n_overtime=int((h.won_ot == 0.5).sum()),
                     n_lost=int((h.won_ot == 0).sum()), obs=h.won_ot.mean())
            bo = (w @ h.won_ot.values) / w.sum(1)
            r['obs_lo'], r['obs_hi'] = np.percentile(bo, [2.5, 97.5])
            for name in ('estimated', 'league-average'):
                pr = h[f'pred_{name}'].values
                k2 = name.replace('-', '_')
                r[f'pred_{k2}'] = pr.mean()
                bd = (w @ (h.won_ot.values - pr)) / w.sum(1)
                r[f'diff_{k2}'] = h.won_ot.mean() - pr.mean()
                r[f'diff_{k2}_lo'], r[f'diff_{k2}_hi'] = np.percentile(bd, [2.5, 97.5])
            obs = h.won_ot.to_numpy()
            est = (h.pred_estimated.to_numpy() - obs) ** 2
            fixed = (h['pred_league-average'].to_numpy() - obs) ** 2
            r.update(mse_estimated=est.mean(), mse_league_average=fixed.mean(),
                     mse_difference=(est - fixed).mean())
            paired = (w @ (est - fixed)) / w.sum(1)
            r['mse_difference_lo'], r['mse_difference_hi'] = np.percentile(paired, [2.5, 97.5])
            rows.append(r)
    return pd.DataFrame(rows).rename(columns={'t_bin': 'start'} if by_start else {})


def completed_scores(L):
    rows = []
    for label, h in [('all', L), ('(0, 6]', L[L.t_dec <= 6])]:
        g = h[h.fouled == 1].dropna(subset=['two_estimated', 'two_league-average'])
        row = dict(t_bin=label, n=len(g), n_games=g.gameId.nunique(), observed=g.won_ot.mean())
        for model in ['estimated', 'league-average']:
            pr = g['two_' + model]
            row[model] = pr.mean()
            row['mse_' + model] = ((pr - g.won_ot)**2).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    sc = json.load(open(RES / 'params_fitted.json'))
    P, F = load()
    par = params_fitted()
    out = dict(annis=annis_table(sc, par), scenarios=scenarios(sc), option=option_value(), option_max=option_scan(),
               factorial=factorial(), worked=worked(), performance=performance(P))
    out['actions'], _ = actions(P, F)
    out['actions_holdout'], held = actions(P, F, held_out=True)
    out['actions_start'] = action_scores(held, by_start=True)
    out['completed_fouls'] = completed_scores(held)
    # Empirical support near the worked example with both sides out of resources.
    near = held[held.t_dec.between(2.5, 3.5) & (held.tol_D == 0) & (held.ftg_O == 0)]
    counts = pd.crosstab(near.s, near.fouled).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    out['near_example'] = counts.rename(index=SNAME, columns={0: 'defend', 1: 'foul'}).rename_axis('start').reset_index()
    for k, df in out.items():
        df.to_csv(RES / f'compare_{k}.csv', index=False, float_format='%.9f' if k in ('actions_holdout', 'actions_start', 'completed_fouls', 'performance') else '%.6f')
        print(f'== {k}')
        print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
