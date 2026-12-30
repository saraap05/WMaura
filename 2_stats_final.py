"""
STEP 2: Kruskal-Wallis (permutation p) + Holm on composite SHARE scores. Reads the files written by step 1.
Composite score per patient = SUM of the shares of all its regions / tracts (size-weighted):
   lesion composite   = % of the lesion lying in the network's regions (regions do not overlap)
   tract composite    = % of the disconnectome credited to the network's tracts (1/k(v) rule, nothing counted twice)
Families:  lesions (AUD_Lesion, OLF_Lesion; Holm over 2)   and   tracts (AUD_Disc, OLF_Disc; Holm over 2)
Run:  python3 2_stats_final.py   (after 1_compute_overlap_final.py)
"""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, rankdata

from config import RESULTS_DIR as IN_DIR
N_PERM, SEED = 10000, 42
GROUPS = ['AUD', 'OLF', 'Other']

df = pd.read_csv(f'{IN_DIR}/per_subject_share.csv')

def holm(p):
    """Holm step-down: k-th smallest p is multiplied by (m - k + 1), running maximum kept, capped at 1."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(run, 1.0)
    return adj

def composite_scores(drop_rois=(), suffix=''):
    d = df[~df['roi'].isin(drop_rois)]
    c = d.groupby(['subject_id', 'group', 'composite'])['share'].sum(min_count=1).unstack('composite')
    c.columns = [f'{x}{suffix}' for x in c.columns]
    return c.reset_index()

def kw_perm(values, groups, n_perm=N_PERM, seed=SEED):
    values, groups = np.asarray(values), np.asarray(groups)
    uniq = np.unique(groups)
    obs = kruskal(*[values[groups == g] for g in uniq])[0]
    rng = np.random.default_rng(seed); null = np.empty(n_perm)
    for i in range(n_perm):
        pg = rng.permutation(groups)                      # ONE shuffle, shared by all groups
        null[i] = kruskal(*[values[pg == g] for g in uniq])[0]
    return obs, (np.sum(null >= obs) + 1) / (n_perm + 1)

def eta2_h(H, N, k=3):
    """Ordinal eta-squared for Kruskal-Wallis: (H - k + 1) / (N - k), floored at 0."""
    return max(0.0, (H - k + 1) / (N - k))

def eff_label(e):
    # cutoffs from Fiel Peres (2026), Biochem Med: small >= .01, medium >= .06, large >= .14
    return 'Negligible' if e < .01 else 'Small' if e < .06 else 'Medium' if e < .14 else 'Large'

def kw_family(comp, cols, title, show=True):
    rows = []
    for col in cols:
        sub = comp.dropna(subset=[col]); N = len(sub)
        if show: print(f"\n{col}\n{sub.groupby('group')[col].agg(['mean', 'median', 'count']).round(3)}")
        H, p = kw_perm(sub[col], sub['group'])
        e = eta2_h(H, N, k=sub['group'].nunique())
        rows.append({'composite': col, 'N': N, 'H': round(H, 3), 'p_perm': round(p, 4),
                     'eta2_H': round(e, 3), 'effect': eff_label(e)})
    out = pd.DataFrame(rows); out['p_holm'] = np.round(holm(out['p_perm']), 4)
    out['significant_holm'] = out['p_holm'] < 0.05
    print(f"\n=== {title} ===\n{out.to_string(index=False)}")
    return out

def pairwise(comp, cols):
    rows = []
    for col in cols:
        sub = comp.dropna(subset=[col]); pr = []
        for g1, g2 in itertools.combinations(GROUPS, 2):
            x, y = sub[sub.group == g1][col], sub[sub.group == g2][col]
            U, p = mannwhitneyu(x, y, alternative='two-sided')
            pr.append({'composite': col, 'pair': f'{g1} vs {g2}', 'median_1': round(x.median(), 3),
                       'median_2': round(y.median(), 3), 'rank_biserial': round(2 * U / (len(x) * len(y)) - 1, 2), 'p': round(p, 4)})
        pr = pd.DataFrame(pr); pr['p_holm'] = np.round(holm(pr['p']), 4); rows.append(pr)
    out = pd.concat(rows)
    print(f"\n=== POST-HOC pairwise (Mann-Whitney, Holm over 3 pairs per composite; descriptive) ===\n{out.to_string(index=False)}")
    return out

# ═════════ MAIN ═════════
comp = composite_scores()
LESION_FAMILY, TRACT_FAMILY = ['AUD_Lesion', 'OLF_Lesion'], ['AUD_Disc', 'OLF_Disc']
res_l = kw_family(comp, LESION_FAMILY, 'LESION composites (share, summed): Kruskal-Wallis, permutation p, Holm over 2')
res_t = kw_family(comp, TRACT_FAMILY,  'TRACT composites (share, summed): Kruskal-Wallis, permutation p, Holm over 2')
pw = pairwise(comp, LESION_FAMILY + TRACT_FAMILY)

# ═════════ SENSITIVITY: leave-one-unit-out (a unit = one structure or pathway) ═════════
#   For every composite, recompute it without each unit in turn. Descriptive: shows what drives each composite.
orig_p = pd.concat([res_l, res_t]).set_index('composite')['p_perm']
rows = []
for comp_name, unit in df[['composite', 'unit']].drop_duplicates().itertuples(index=False):
    d = df[
        ~(
            (df['composite'] == comp_name) &
            (df['unit'] == unit)
        )
    ]
    c = d.groupby(['subject_id', 'group', 'composite'])['share'].sum(min_count=1).unstack('composite')[comp_name].dropna().reset_index()
    H, p = kw_perm(c[comp_name], c['group'], n_perm=5000)
    rows.append({'composite': comp_name, 'left_out_unit': unit, 'H': round(H, 3), 'p_perm': round(p, 4),
                 'p_with_all_units': orig_p[comp_name]})
res_n = pd.DataFrame(rows)
print(f"\n=== SENSITIVITY: composite recomputed without one unit at a time (descriptive, no correction) ===\n{res_n.to_string(index=False)}")

# ═════════ GROUP DESCRIPTIVES: lesion size, disconnectome size, lateral temporal location ═════════
cov = pd.read_csv(f'{IN_DIR}/subject_covariates.csv')
desc_rows = []
for col in ['lesion_ml', 'disc_vox_bin', 'lat_temporal_share']:
    sub = cov.dropna(subset=[col]); H, p = kw_perm(sub[col], sub['group'], n_perm=5000)
    q = sub.groupby('group')[col].quantile([.25, .5, .75]).unstack()
    desc_rows.append({'variable': col, 'KW_p_descriptive': round(p, 4),
                      **{f'{g} median [IQR]': f"{q.loc[g, .5]:.1f} [{q.loc[g, .25]:.1f}-{q.loc[g, .75]:.1f}]" for g in GROUPS}})
res_d = pd.DataFrame(desc_rows)
print(f"\n=== GROUP DESCRIPTIVES (not corrected; these are context for the analyses, not hypotheses) ===\n{res_d.to_string(index=False)}")

dice_path = f'{IN_DIR}/dice_pairs.csv'
try:
    dp = pd.read_csv(dice_path)
    dp['pair'] = dp.apply(lambda r: r.group_a if r.group_a == r.group_b else ' vs '.join(sorted([r.group_a, r.group_b], key=GROUPS.index)), axis=1)
    res_dice = dp.groupby('pair')[['dice_lesion', 'dice_disc']].agg(['median', 'count']).round(3)
    print(f"\n=== DICE OVERLAP between patients' binary maps (median over patient pairs; within-group and between-group) ===\n{res_dice.to_string()}")
    res_dice.to_csv(f'{IN_DIR}/dice_summary.csv')
except FileNotFoundError:
    print("\n(no dice_pairs.csv found - rerun 1_compute_overlap_final.py)")

# ═════════ TRACT COMPOSITES ADJUSTED FOR LOCATION (Freedman-Lane permutation test on ranks) ═════════
#   Covariate: lesion share in middle + inferior temporal gyri (the ILF course).
#   Sensitivity adds log lesion volume. Only 1-2 covariates because the auditory group has 7 patients.
def fl_group_test(y, X0, G, n_perm=N_PERM, seed=SEED):
    y = rankdata(y); b0 = np.linalg.lstsq(X0, y, rcond=None)[0]; fit0, res0 = X0 @ b0, y - X0 @ b0
    X1 = np.hstack([X0, G])
    def F(v):
        r0 = v - X0 @ np.linalg.lstsq(X0, v, rcond=None)[0]; r1 = v - X1 @ np.linalg.lstsq(X1, v, rcond=None)[0]
        return ((r0 @ r0 - r1 @ r1) / G.shape[1]) / ((r1 @ r1) / (len(v) - X1.shape[1]))
    obs = F(y); rng = np.random.default_rng(seed)
    null = np.array([F(fit0 + rng.permutation(res0)) for _ in range(n_perm)])
    return obs, (np.sum(null >= obs) + 1) / (n_perm + 1)

def adjusted(compdf, col, covs, label):
    d = compdf.merge(cov[['subject_id'] + covs], on='subject_id').dropna(subset=[col] + covs).reset_index(drop=True)
    cols = [np.ones(len(d))] + [rankdata(np.log(d[c]) if c == 'lesion_ml' else d[c]) for c in covs]
    X0 = np.column_stack(cols)
    G = pd.get_dummies(d['group']).reindex(columns=GROUPS, fill_value=0).astype(float).values[:, 1:]
    F_, p = fl_group_test(d[col].values, X0, G)
    pr = []
    for g1, g2 in itertools.combinations(GROUPS, 2):
        e = d[d.group.isin([g1, g2])].reset_index(drop=True)
        Xe = np.column_stack([np.ones(len(e))] + [rankdata(np.log(e[c]) if c == 'lesion_ml' else e[c]) for c in covs])
        _, pp = fl_group_test(e[col].values, Xe, (e['group'] == g1).astype(float).values[:, None], n_perm=5000)
        pr.append((f'{g1} vs {g2}', pp))
    pw = pd.DataFrame(pr, columns=['pair', 'p_perm']); pw['p_holm'] = np.round(holm(pw['p_perm']), 4)
    return {'composite': col, 'adjusted_for': label, 'N': len(d), 'F_group': round(F_, 3), 'p_perm': round(p, 4)}, pw.assign(composite=col, adjusted_for=label)

adj_rows, adj_pw = [], []
for col in TRACT_FAMILY:
    for covs, label in [(['lat_temporal_share'], 'lateral temporal share'),
                        (['lat_temporal_share', 'lesion_ml'], 'lateral temporal share + log lesion volume'),
                        (['disc_vox_bin'], 'disconnectome volume only'),
                        (['lesion_ml'], 'log lesion volume only'),
                        (['lat_temporal_share', 'disc_vox_bin'], 'lateral temporal share + disconnectome volume'),
                        (['lat_temporal_share', 'lesion_ml', 'disc_vox_bin'], 'lateral temporal + lesion vol + disconnectome vol')]:
        r, pw_ = adjusted(comp, col, covs, label); adj_rows.append(r); adj_pw.append(pw_)

res_a = pd.DataFrame(adj_rows)
res_a['p_holm_over_tract_family'] = res_a.groupby('adjusted_for')['p_perm'].transform(lambda s: np.round(holm(s), 4))
print(f"\n=== TRACT composites: group effect AFTER adjusting for location (Holm over the 2 tract composites per adjustment) ===\n{res_a.to_string(index=False)}")
res_apw = pd.concat(adj_pw)
print(f"\n=== Pairwise, adjusted (Holm over 3 pairs) ===\n{res_apw[['composite', 'adjusted_for', 'pair', 'p_perm', 'p_holm']].to_string(index=False)}")
# ═════════ ABSOLUTE DISCONNECTED VOLUME IN TRACTS (ml): control for the denominator ═════════
ab = (df[df.map_type == 'disconnectome'].groupby(['subject_id', 'group', 'composite'])['abs_ml']
        .sum(min_count=1).unstack('composite'))
ab.columns = [f'{c}_ml' for c in ab.columns]
ab = ab.reset_index()
ABS_FAMILY = ['AUD_Disc_ml', 'OLF_Disc_ml']
res_abs = kw_family(ab, ABS_FAMILY, 'ABSOLUTE tract volume (ml): Kruskal-Wallis, permutation p, Holm over 2')
pw_abs  = pairwise(ab, ABS_FAMILY)

abs_rows, abs_pw = [], []
for col in ABS_FAMILY:
    for covs, label in [(['lat_temporal_share'], 'lateral temporal share'),
                        (['lat_temporal_share', 'lesion_ml'], 'lateral temporal share + log lesion volume')]:
        r, p_ = adjusted(ab, col, covs, label); abs_rows.append(r); abs_pw.append(p_)
res_abs_adj = pd.DataFrame(abs_rows)
res_abs_adj['p_holm'] = res_abs_adj.groupby('adjusted_for')['p_perm'].transform(lambda s: np.round(holm(s), 4))
print(f"\n=== ABSOLUTE tract volume, adjusted for location ===\n{res_abs_adj.to_string(index=False)}")
res_abs_apw = pd.concat(abs_pw)
print(f"\n=== Pairwise, absolute, adjusted (Holm over 3 pairs) ===\n"
      f"{res_abs_apw[['composite', 'adjusted_for', 'pair', 'p_perm', 'p_holm']].to_string(index=False)}")

# Is the share mechanically tied to map size? Spearman of AUD_Disc share vs disconnectome volume
from scipy.stats import spearmanr
chk = comp.merge(cov[['subject_id', 'disc_vox_bin']], on='subject_id')
for g in [None] + GROUPS:
    s = chk if g is None else chk[chk.group == g]
    rho, p_ = spearmanr(s['AUD_Disc'], s['disc_vox_bin'])
    print(f"Spearman AUD_Disc share vs disc volume, {g or 'all'} (n={len(s)}): rho={rho:.2f}, p={p_:.3f}")

res_abs.to_csv(f'{IN_DIR}/stats_abs_kw.csv', index=False); pw_abs.to_csv(f'{IN_DIR}/stats_abs_posthoc.csv', index=False)
res_abs_adj.to_csv(f'{IN_DIR}/stats_abs_adjusted.csv', index=False); res_abs_apw.to_csv(f'{IN_DIR}/stats_abs_adjusted_pairwise.csv', index=False)
res_d.to_csv(f'{IN_DIR}/group_descriptives.csv', index=False)
res_a.to_csv(f'{IN_DIR}/stats_location_adjusted.csv', index=False); res_apw.to_csv(f'{IN_DIR}/stats_location_adjusted_pairwise.csv', index=False)

# ═════════ PER FILE (exploratory): which region / tract drives each composite ═════════
rows = []
for (mt, roi), g in df.groupby(['map_type', 'roi']):
    H, p = kw_perm(g['share'], g['group'], n_perm=5000)
    rows.append({'map_type': mt, 'roi': roi, 'H': round(H, 3), 'p_perm': round(p, 4),
                 **{f'median_{k}': round(g[g.group == k]['share'].median(), 3) for k in GROUPS}})
res_f = pd.DataFrame(rows)
res_f['p_holm'] = res_f.groupby('map_type')['p_perm'].transform(lambda s: np.round(holm(s), 4))
print(f"\n=== PER REGION / TRACT, exploratory (Holm within lesions and within tracts) ===\n{res_f.to_string(index=False)}")

comp.to_csv(f'{IN_DIR}/composite_scores.csv', index=False)
pd.concat([res_l.assign(family='lesion'), res_t.assign(family='tract')]).to_csv(f'{IN_DIR}/stats_kw_holm.csv', index=False)
res_n.to_csv(f'{IN_DIR}/stats_leave_one_out.csv', index=False)
pw.to_csv(f'{IN_DIR}/stats_posthoc.csv', index=False); res_f.to_csv(f'{IN_DIR}/stats_per_roi.csv', index=False)
print(f"\nSaved to {IN_DIR}")

# ═════════ SENSITIVITY: excluding the two highest-scoring AUD patients ═════════
top2 = comp[comp.group == 'AUD'].nlargest(2, 'AUD_Disc')['subject_id'].tolist()
print('excluded:', top2)
s = comp[~comp.subject_id.isin(top2)]
H, p = kw_perm(s['AUD_Disc'], s['group'])
print(f'H = {H:.2f}, p = {p:.3f}, n = {len(s)}')
pairwise(s, ['AUD_Disc'])