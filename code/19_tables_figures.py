"""Figures 1 and 2, Figures S1 to S5, and the formatted tables for the manuscript and the supplement.

Figures are black and white with a grey gradient. One highlighted line per figure is in colour (#257de0, the
first categorical slot of the reference palette). Tables are written as CSV files with formatted strings, and the
three rules (above the header row, below the header row, below the last row) are applied when the tables are
placed in Google Docs.

Stages: figures, tables. Outputs go to output/exhibits.
"""
import sys
import pathlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'exhibits'
OUT.mkdir(parents=True, exist_ok=True)

HL = '#257de0'          # highlighted series
INK = '#191919'         # primary text
INK2 = '#666666'        # secondary text and reference lines
AXIS = '#999999'
BAR = '#c8c8c8'
BAR_DARK = '#6e6e6e'
STATE_NAME = {'CA': 'California', 'MN': 'Minnesota', 'NY': 'New York', 'OR': 'Oregon', 'WA': 'Washington'}

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def pct(b):
    return 100 * (np.exp(b) - 1)


def kof(term):
    return int(term.split('_')[1])


def gradient_band(ax, k, coef, se, levels=24, top=0.95, light='#f0f0f0', dark='#ababab'):
    """Nested intervals from the 95% interval inwards, lightest outside, darkest at the centre."""
    c0 = np.array(matplotlib.colors.to_rgb(light))
    c1 = np.array(matplotlib.colors.to_rgb(dark))
    qs = np.linspace(top, 0.05, levels)
    for i, q in enumerate(qs):
        z = stats.norm.ppf(0.5 + q / 2)
        col = c0 + (c1 - c0) * (i / (levels - 1))
        ax.fill_between(k, pct(coef - z * se), pct(coef + z * se), color=col, lw=0, zorder=1)


def with_reference(df):
    """Add the reference year (event time -1, fixed at zero) and sort by event time."""
    d = df[['term', 'coef', 'se']].copy()
    d['k'] = d['term'].map(kof)
    d = pd.concat([d, pd.DataFrame([{'term': 'event_-1', 'coef': 0.0, 'se': 0.0, 'k': -1}])])
    return d.sort_values('k').reset_index(drop=True)


def style_axes(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3)


def event_figure(main, comp, main_label, comp_label, path, note_law='Law in force'):
    """main is drawn with a gradient band and the highlight colour, comp as a dashed black line."""
    m = with_reference(main)
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    gradient_band(ax, m['k'].values, m['coef'].values, m['se'].values)
    ax.axhline(0, color='#bdbdbd', lw=0.6, zorder=2)
    ax.axvline(-0.5, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=2)
    ax.text(-0.42, 0.98, note_law, transform=ax.get_xaxis_transform(), ha='left', va='top', color=INK2,
            fontsize=8.5)
    if comp is not None:
        c = with_reference(comp)
        c = c[(c['k'] >= m['k'].min()) & (c['k'] <= m['k'].max())]
        ax.plot(c['k'], pct(c['coef']), color=INK, lw=1.1, ls=(0, (4, 2.5)), marker='o', ms=4.2, mfc='white',
                mec=INK, mew=0.9, zorder=3)
    ax.plot(m['k'], pct(m['coef']), color=HL, lw=1.6, marker='o', ms=4.8, mfc=HL, mec='white', mew=0.8,
            zorder=4)
    ks = list(range(int(m['k'].min()), int(m['k'].max()) + 1))
    ax.set_xticks(ks)
    ax.set_xlim(ks[0] - 0.4, ks[-1] + 0.4)
    ax.set_xlabel('Years relative to the first year the law was in force')
    ax.set_ylabel('Change in DART cases relative to\nthe reference year (%)')
    style_axes(ax)
    handles = [Line2D([], [], color=HL, lw=1.6, marker='o', ms=4.8, mfc=HL, mec='white', label=main_label),
               Patch(facecolor='#c4c4c4', edgecolor='none', label='95% interval')]
    if comp is not None:
        handles.append(Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 2.5)), marker='o', ms=4.2, mfc='white',
                              mec=INK, label=comp_label))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, handlelength=2.6,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ['png', 'pdf']:
        fig.savefig(path.with_suffix('.' + ext), bbox_inches='tight')
    plt.close(fig)


def figure1():
    es = pd.read_csv(ROOT / 'output' / 'inference' / 'event_study_h1.csv')
    es['se'] = es['se_ri']
    e = pd.read_csv(ROOT / 'output' / 'estimates' / 'event_studies.csv')
    ca = e[(e['sample'] == 'covered') & (e['outcome'] == 'dart_cases') & (e['stacks'] == 'CA')]
    event_figure(es, ca, 'Pooled estimate, five laws', 'California alone', OUT / 'figure1_event_study')


def figures_s():
    e = pd.read_csv(ROOT / 'output' / 'estimates' / 'event_studies.csv')
    m = (e['sample'] == 'covered') & (e['outcome'] == 'dart_cases')
    pooled = e[m & (e['stacks'] == 'pooled')]
    for i, s in enumerate(['CA', 'NY', 'MN', 'WA', 'OR'], start=1):
        d = e[m & (e['stacks'] == s)]
        event_figure(d, pooled, STATE_NAME[s] + ' alone', 'Pooled estimate, five laws',
                     OUT / ('figure_s%d_event_study_%s' % (i, s)))


def figure2():
    h = pd.read_csv(ROOT / 'output' / 'bunching' / 'figure2_histogram.csv')
    be = pd.read_csv(ROOT / 'output' / 'bunching' / 'bunching_estimates.csv')
    b = be[(be['spec'] == 'baseline') & (be['group'] == 'trigger_CA_MN')].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    titles = {'pre': 'Years before the laws', 'post': 'Years with the laws in force'}
    for ax, per in zip(axes, ['pre', 'post']):
        d = h[h['period'] == per]
        inside = (d['mid'] >= 0.90) & (d['mid'] < 1.00)
        ax.bar(d['mid'], d['count'], width=0.042, color=np.where(inside, BAR_DARK, BAR), lw=0, zorder=2)
        ax.plot(d['mid'], d['counterfactual'], color=HL, lw=1.6, zorder=4)
        ax.axvline(1.0, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=3)
        ax.text(1.04, 0.97, 'Trigger', transform=ax.get_xaxis_transform(), ha='left', va='top', color=INK2,
                fontsize=8.5)
        bv = b['b_pre'] if per == 'pre' else b['b_post']
        n = int(b['n_pre'] if per == 'pre' else b['n_post'])
        ax.text(0.98, 0.80, 'Excess mass %s\n%s site-years' % (('%+.2f' % bv).replace('-', '\u2212'),
                                                                format(n, ',')), transform=ax.transAxes,
                ha='right', va='top', color=INK2, fontsize=8.5)
        ax.set_title(titles[per], loc='left', color=INK)
        ax.set_xlim(0, 3)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        ax.set_xlabel('Site TRC rate as a multiple of the trigger')
        style_axes(ax)
    axes[0].set_ylabel('Site-years per bin of 0.05')
    handles = [Patch(facecolor=BAR, edgecolor='none', label='Site-years'),
               Patch(facecolor=BAR_DARK, edgecolor='none', label='Site-years in the excluded interval'),
               Line2D([], [], color=HL, lw=1.6, label='Counterfactual, polynomial of degree 7')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ['png', 'pdf']:
        fig.savefig((OUT / 'figure2_bunching').with_suffix('.' + ext), bbox_inches='tight')
    plt.close(fig)


def run_figures():
    figure2()
    figures_s()
    if (ROOT / 'output' / 'inference' / 'event_study_h1.csv').exists():
        figure1()
    else:
        print('Figure 1 waits for 16_inference.py summary')
    print(sorted(p.name for p in OUT.glob('*.png')))


# ============================================================================================ tables
TAB = OUT / 'tables'
EST = ROOT / 'output' / 'estimates'
INF = ROOT / 'output' / 'inference'
ROB = ROOT / 'output' / 'robustness'
BUN = ROOT / 'output' / 'bunching'
COMP = ROOT / 'output' / 'composition'
OTAB = ROOT / 'output' / 'tables'
MINUS = '\u2212'
NA = 'n.a.'
ORDER = ['CA', 'NY', 'MN', 'WA', 'OR']
REG = []

LAW_TEXT = {
    'CA': dict(law='Assembly Bill 701 (2021)', in_force='1 January 2022', first_full=2022, ref=2021, site=100,
               naics='493110, 423, 424, 454110', couriers='No', trigger='1.5 times the warehousing average'),
    'NY': dict(law='Warehouse Worker Protection Act (2022)', in_force='19 June 2023', first_full=2024, ref=2022,
               site=100, naics='493 except 493130, 423, 424, 454110', couriers='Yes', trigger='No trigger'),
    'MN': dict(law='Minnesota Statutes 182.6526', in_force='1 August 2023', first_full=2024, ref=2022, site=250,
               naics='493110, 423, 424, 454110', couriers='Yes', trigger='1.3 times the industry average'),
    'WA': dict(law='Revised Code of Washington 49.84', in_force='1 July 2024', first_full=2025, ref=2023,
               site=100, naics='493 except 493130, 423, 424, 454110', couriers='No', trigger='No trigger'),
    'OR': dict(law='House Bill 4127 (2024)', in_force='1 January 2025', first_full=2025, ref=2024, site=100,
               naics='493 except 493120 and 493130, 423 and 424 except five codes, 454110', couriers='No',
               trigger='No trigger'),
}

# Rows of the hypothesis tables: (label, hypothesis key in checks.csv, term)
HROWS = [('H1, covered sites', 'H1', 'treat_post'),
         ('H2a, Amazon sites against other covered sites', 'H2a', 'treat_post_x_amazon'),
         ('H2b, warehousing and electronic shopping against wholesale', 'H2b', 'treat_post_x_warehousing'),
         ('Couriers against wholesale, New York and Minnesota', 'H2b', 'treat_post_x_courier'),
         ('H4a, small uncovered sites', 'H4a', 'treat_post'),
         ('H4b, uncovered couriers', 'H4b', 'treat_post')]
OUTCOME = {'dart_cases': 'DART cases', 'trc_cases': 'TRC cases', 'total_dafw_cases': 'DAFW cases',
           'total_djtr_cases': 'DJTR cases', 'djtr_other_cases': 'DJTR and other recordable cases',
           'other_cases': 'Other recordable cases', 'total_injuries': 'Injuries',
           'dafw_days_cap_per_case': 'Days away per DAFW case', 'djtr_days_cap_per_case': 'Days restricted per DJTR case'}


def sg(x, d=1):
    """Signed number with a true minus sign."""
    if x is None or pd.isna(x):
        return NA
    v = round(float(x), d)
    if v == 0:
        return '%.*f' % (d, 0.0)
    return ('%+.*f' % (d, v)).replace('-', MINUS)


def nm(x, d=1):
    if x is None or pd.isna(x):
        return NA
    return ('%.*f' % (d, float(x))).replace('-', MINUS)


def pv(p):
    if p is None or pd.isna(p):
        return NA
    return '<0.001' if p < 0.001 else '%.3f' % p


def ci(lo, hi, d=1):
    if pd.isna(lo) or pd.isna(hi):
        return NA
    return '%s to %s' % (sg(lo, d), sg(hi, d))


def it(x):
    return NA if x is None or pd.isna(x) else format(int(round(float(x))), ',')


GROUP = {'comparison': 'Comparison states', 'later_acting': 'Later-acting states', 'later-acting': 'Later-acting states',
         'comparison, State Plan': 'Comparison states, State Plan', 'comparison, federal OSHA':
         'Comparison states, federal OSHA', 'other': 'Other states'}


def grp(x):
    return STATE_NAME.get(x, GROUP.get(x, x))


def save(name, df, title):
    df = df.astype(str)
    if 'State group' in df.columns:
        df['State group'] = df['State group'].map(grp)
    df.to_csv(TAB / (name + '.csv'), index=False)
    REG.append({'table': name, 'title': title, 'rows': len(df), 'columns': df.shape[1]})


def need(*paths):
    miss = [str(q.relative_to(ROOT)) for q in paths if not q.exists()]
    if miss:
        print('waiting for', ', '.join(miss))
    return not miss


def rate100(cases, hours):
    return 200000 * cases / hours if hours > 0 else np.nan


def ref_rows():
    a = pd.read_parquet(ROOT / 'data' / 'analysis.parquet',
                        columns=['stack', 'site_id', 'role', 'event_time', 'covered_site', 'amazon_ref', 'employees',
                                 'hours', 'dart_cases', 'trc_cases', 'industry_group'])
    return a[(a['event_time'] == -1) & a['covered_site']]


# ---------------------------------------------------------------------------------------------- main
def table1(ref):
    sc = pd.read_csv(OTAB / 'stack_counts.csv')
    sc = sc[(sc['sample'] == 'covered_site') & (sc['role'] == 'treated')].set_index('stack')
    rows = []
    for s in ORDER:
        L = LAW_TEXT[s]
        r = ref[(ref['stack'] == s) & (ref['role'] == 'treated')]
        assert len(r) == sc.loc[s, 'sites'], s
        rows.append({'State': STATE_NAME[s], 'Law': L['law'], 'In force': L['in_force'],
                     'First full year': L['first_full'], 'Reference year': L['ref'],
                     'Employees at one site': it(L['site']), 'Employees in the state': '1,000',
                     'NAICS codes covered': L['naics'], 'Couriers covered': L['couriers'],
                     'Injury trigger': L['trigger'], 'Covered sites': it(len(r)),
                     'Amazon sites': it(sc.loc[s, 'amazon_sites']),
                     'DART rate': nm(rate100(r['dart_cases'].sum(), r['hours'].sum()), 2)})
    save('table1_laws', pd.DataFrame(rows), 'Table 1. State warehouse quota laws and covered sites')


def inference_rows():
    T = pd.read_csv(INF / 'inference_summary.csv').set_index('hypothesis')
    return T


def table2():
    if not need(INF / 'inference_summary.csv'):
        return
    T = inference_rows()
    m = pd.read_csv(EST / 'main_estimates.csv')
    m = m[m['stacks'] == 'all']
    rows = []
    for label, h, term in HROWS:
        r = m[(m['hypothesis'] == h) & (m['term'] == term) & (m['outcome'] == 'dart_cases')].iloc[0]
        key = h if term != 'treat_post_x_courier' else None
        t = T.loc[key] if key in T.index else None
        if t is not None:
            power = -t['fall_80_power_pct'] if h in ['H1', 'H2a', 'H2b'] else t['rise_80_power_pct']
        rows.append({'Estimate': label, 'Sites': it(r['n_units']), 'Treated sites': it(r['n_treated_units']),
                     'States': it(r['n_clusters']), 'Change (%)': sg(r['pct']),
                     '95% interval (%)': ci(r['pct_lo'], r['pct_hi']), 'p, state clusters': pv(r['p_cluster']),
                     'p, randomisation': pv(t['p_ri']) if t is not None else NA,
                     'p, Holm': pv(t['p_holm']) if t is not None else NA,
                     'Change found with 80% power (%)': sg(power) if t is not None else NA})
    save('table2_dart', pd.DataFrame(rows), 'Table 2. Change in DART cases after the quota laws')


def table3():
    if not need(INF / 'inference_summary.csv', COMP / 'log_outcomes.csv'):
        return
    T = inference_rows()
    m = pd.read_csv(EST / 'main_estimates.csv')
    j = pd.read_csv(EST / 'case_type_joint.csv').set_index('contrast')
    be = pd.read_csv(BUN / 'bunching_estimates.csv')
    be = be[be['spec'] == 'baseline'].set_index('group')
    bs = pd.read_csv(BUN / 'bunching_bootstrap.csv')
    de = pd.read_csv(COMP / 'density_exit.csv')
    de = de[de['stack'] == 'pooled'].set_index('outcome')
    lo = pd.read_csv(COMP / 'log_outcomes.csv').set_index('outcome')
    rows = []

    def add(panel, label, est, interval=NA, p_cl=NA, p_ri=NA, p_holm=NA):
        rows.append({'Panel': panel, 'Measure': label, 'Estimate': est, '95% interval': interval,
                     'p, state clusters or bootstrap': p_cl, 'p, randomisation': p_ri, 'p, Holm': p_holm})

    A = 'A. Bunching below the injury trigger, California and Minnesota'
    g = be.loc['trigger_CA_MN']
    add(A, 'Excess mass before the laws', sg(g['b_pre'], 3))
    add(A, 'Excess mass with the laws in force', sg(g['b_post'], 3))
    add(A, 'Change in excess mass', sg(g['change'], 3))
    d = be.loc['DiD_vs_comparison_states', 'change']
    sd = bs['DiD_vs_comparison_states'].std()
    add(A, 'H3a, change against comparison states', sg(d, 3), '%s to %s' % (sg(d - 1.96 * sd, 3), sg(d + 1.96 * sd, 3)), pv(T.loc['H3a', 'p_cluster']),
        pv(T.loc['H3a', 'p_ri']), pv(T.loc['H3a', 'p_holm']))
    d2 = be.loc['DiD_vs_no_trigger_NY_OR_WA', 'change']
    sd2 = bs['DiD_vs_no_trigger_NY_OR_WA'].std()
    add(A, 'Change against New York, Oregon and Washington', sg(d2, 3),
        '%s to %s' % (sg(d2 - 1.96 * sd2, 3), sg(d2 + 1.96 * sd2, 3)),
        pv(2 * stats.norm.sf(abs(d2 / sd2))))

    B = 'B. Case types and days per case, covered sites in California and Minnesota (%)'
    mm = m[(m['sample'] == 'covered_ca_mn') & (m['term'] == 'treat_post')]
    for o in ['total_dafw_cases', 'djtr_other_cases', 'total_djtr_cases', 'other_cases']:
        r = mm[mm['outcome'] == o].iloc[0]
        add(B, OUTCOME[o], sg(r['pct']), ci(r['pct_lo'], r['pct_hi']), pv(r['p_cluster']))
    c = j.loc['djtr_other_cases minus total_dafw_cases']
    add(B, 'H3b, DJTR and other cases against DAFW cases', sg(pct(c['diff'])),
        ci(pct(c['diff'] - 1.96 * c['se']), pct(c['diff'] + 1.96 * c['se'])), pv(c['p_cluster']),
        pv(T.loc['H3b', 'p_ri']), pv(T.loc['H3b', 'p_holm']))
    for o in ['dafw_days_cap_per_case', 'djtr_days_cap_per_case']:
        r = mm[mm['outcome'] == o].iloc[0]
        add(B, OUTCOME[o], sg(r['pct']), ci(r['pct_lo'], r['pct_hi']), pv(r['p_cluster']),
            pv(T.loc['H3b_days', 'p_ri']) if o.startswith('dafw') else NA)

    C = 'C. Size and survival of covered sites, all five laws'
    for o, lab in [('density_below_threshold', 'Sites just below the size threshold (percentage points)'),
                   ('exit_next_year', 'Sites that leave the data the next year (percentage points)')]:
        r = de.loc[o]
        add(C, lab, sg(r['estimate_pp'], 2), NA, NA, pv(r['p_ri']))
    for o, lab in [('log_employees', 'Employees (%)'), ('log_hours', 'Hours worked (%)')]:
        r = m[(m['hypothesis'] == 'composition') & (m['outcome'] == o) & (m['term'] == 'treat_post')].iloc[0]
        add(C, lab, sg(r['pct']), ci(r['pct_lo'], r['pct_hi']), pv(r['p_cluster']),
            pv(lo.loc[o, 'p_ri']) if o in lo.index else NA)
    save('table3_mechanisms', pd.DataFrame(rows), 'Table 3. Bunching, case types and site composition')


# ------------------------------------------------------------------------------------------ supplement
NAICS_TITLE = [
    ('493110', 'General warehousing and storage'), ('493120', 'Refrigerated warehousing and storage'),
    ('493130', 'Farm product warehousing and storage'), ('493190', 'Other warehousing and storage'),
    ('423', 'Merchant wholesalers, durable goods'),
    ('423450', 'Medical, dental and hospital equipment and supplies merchant wholesalers'),
    ('424', 'Merchant wholesalers, nondurable goods'),
    ('424210', 'Drugs and druggists\u2019 sundries merchant wholesalers'),
    ('424490', 'Other grocery and related products merchant wholesalers'),
    ('424810', 'Beer and ale merchant wholesalers'),
    ('424820', 'Wine and distilled alcoholic beverage merchant wholesalers'),
    ('454110', 'Electronic shopping and mail-order houses'), ('492110', 'Couriers and express delivery services')]


def s1_statutes():
    rows = []
    extra = {'CA': 'Report to the Legislature due 1 January 2023',
             'NY': 'Injury reduction programme under Labor Law 789 from 1 June 2025',
             'MN': 'Break clause covers meal, rest and prayer periods and safety standards',
             'WA': 'Break clause covers rest breaks, bathroom use and safety rights',
             'OR': 'Exemption for employers under a collective agreement that covers performance metrics'}
    for s in ORDER:
        L = LAW_TEXT[s]
        rows.append({'State': STATE_NAME[s], 'Law': L['law'], 'In force': L['in_force'],
                     'Partial first year in the data': 'Yes' if s in ['NY', 'MN', 'WA'] else 'No',
                     'Reference year': L['ref'], 'Employees at one site': it(L['site']),
                     'Employees in the state': '1,000', 'NAICS codes covered': L['naics'],
                     'Couriers covered': L['couriers'], 'Injury trigger': L['trigger'],
                     'Other provisions': extra[s]})
    save('table_s1_statutes', pd.DataFrame(rows), 'Table S1. Statute coding')


def s2_naics():
    cov = {'CA': {'493110', '423', '424', '454110'},
           'NY': {'493110', '493120', '493190', '423', '424', '454110', '492110', '423450', '424210', '424490',
                  '424810', '424820'},
           'MN': {'493110', '423', '424', '454110', '492110', '423450', '424210', '424490', '424810', '424820'},
           'WA': {'493110', '493120', '493190', '423', '424', '454110', '423450', '424210', '424490', '424810',
                  '424820'},
           'OR': {'493110', '493190', '423', '424', '454110'}}
    for s in ['CA']:
        cov[s] |= {'423450', '424210', '424490', '424810', '424820'}
    rows = []
    for code, title in NAICS_TITLE:
        r = {'NAICS': code, 'Industry': title}
        for s in ORDER:
            if code in cov[s]:
                r[STATE_NAME[s]] = 'Covered'
            elif code == '492110':
                r[STATE_NAME[s]] = 'Courier sample'
            elif code.startswith('493'):
                r[STATE_NAME[s]] = 'Placebo industry'
            else:
                r[STATE_NAME[s]] = 'Not covered'
        rows.append(r)
    save('table_s2_naics', pd.DataFrame(rows), 'Table S2. Industry codes covered by each law')


def s_existing():
    d = pd.read_csv(OTAB / 'table_s3_cleaning_by_year.csv')
    d = d.set_index('year').T.reset_index().rename(columns={'index': 'Step'})
    d['Step'] = d['Step'].str.replace('_', ' ').str.capitalize()
    for c in d.columns[1:]:
        d[c] = d[c].map(it)
    save('table_s3_cleaning', d, 'Table S3. Cleaning of the OSHA Form 300A files by year')

    d = pd.read_csv(OTAB / 'table_s4_link_rates.csv')
    d = d.pivot_table(index=['grp', 'method'], columns='year_t', values='share_linked_t1').reset_index()
    d.columns = ['State group', 'Linking rule'] + [str(c) for c in d.columns[2:]]
    for c in d.columns[2:]:
        d[c] = (100 * d[c]).map(lambda x: nm(x, 1))
    save('table_s4_links', d, 'Table S4. Share of sites linked to the next year (%)')

    d = pd.read_csv(OTAB / 'table_s5_sites_by_state_naics_size_year.csv')
    d = d.pivot_table(index=['grp', 'naics_group', 'size_band'], columns='file_year', values='sites',
                      aggfunc='sum', fill_value=0).reset_index()
    band = {'1 to 19': 0, '20 to 99': 1, '100 to 249': 2, '250 to 999': 3, '1,000 or more': 4}
    d['_b'] = d['size_band'].map(band)
    d = d.sort_values(['grp', 'naics_group', '_b']).drop(columns='_b')
    d.columns = ['State group', 'NAICS group', 'Employees'] + [str(c) for c in d.columns[3:]]
    for c in d.columns[3:]:
        d[c] = d[c].map(it)
    save('table_s5_sites', d, 'Table S5. Sites by state group, industry, size and year')

    d = pd.read_csv(OTAB / 'table_s25_overexertion_share.csv')
    d = pd.DataFrame({'State group': d['state_group'], 'Year': d['file_year'], 'Sites': d['sites'].map(it),
                      'Cases': d['cases'].map(it),
                      'Overexertion in the text (%)': (100 * d['share_exert_text']).map(nm),
                      'Overexertion by OSHA code (%)': (100 * d['share_exert_code']).map(nm),
                      'Musculoskeletal disorder by OSHA code (%)': (100 * d['share_msd_code']).map(nm)})
    save('table_s25_overexertion', d, 'Table S25. Share of cases caused by overexertion')

    d = pd.read_csv(OTAB / 'table_s27_inspections_long.csv')
    d = pd.DataFrame({'State group': d['state_group'], 'Year': d['year'], 'Inspections': d['inspections'].map(it),
                      'Programmed': d['programmed'].map(it), 'Warehouse emphasis programme': d['nep_warehouse'].map(it),
                      'Sites with 100 or more employees': d['sites_100plus'].map(it),
                      'Inspections per 100 sites': d['inspections_per_100_sites'].map(nm),
                      'Emphasis inspections per 100 sites': d['nep_per_100_sites'].map(lambda x: nm(x, 2))})
    save('table_s27_inspections', d, 'Table S27. OSHA inspections of warehouse sites')

    d = pd.read_csv(OTAB / 'table_s28_sir_coverage.csv')
    d = pd.DataFrame({'State group': d['state_group'], 'Year': d['file_year'],
                      'Sites with 100 or more employees': d['sites_100plus'].map(it),
                      'Sites with a severe injury report': d['sites_with_report'].map(it),
                      'Share of sites (%)': (100 * d['share_sites_with_report']).map(lambda x: nm(x, 2)),
                      'Reports matched to a site (%)': (100 * d['share_reports_matched']).map(nm)})
    save('table_s28_severe_injury_reports', d, 'Table S28. Severe injury reports matched to sites')

    d = pd.read_csv(OTAB / 'day_cap_counts.csv')
    d = pd.DataFrame({'Sample': d['sample'], 'Site-years': d['site_years'].map(it),
                      'Over the cap on total days': d['over_cap_total'].map(it),
                      'Over the cap on DAFW or DJTR days': d['over_cap_any'].map(it),
                      'Days reported': d['days_reported'].map(it), 'Days after the cap': d['days_after_cap'].map(it)})
    save('table_s22b_day_cap', d, 'Table S22b. Site-years over the cap of 180 days per DART case')


def s6_balance(ref):
    rows = []
    for s in ORDER:
        for role, lab in [('treated', 'Covered sites in ' + STATE_NAME[s]), ('comparison', 'Comparison states'),
                          ('later_acting', 'Later-acting states')]:
            r = ref[(ref['stack'] == s) & (ref['role'] == role)]
            ig = r['industry_group'].value_counts(normalize=True)
            rows.append({'Stack': STATE_NAME[s], 'Group': lab, 'Sites': it(len(r)),
                         'Mean employees': it(r['employees'].mean()),
                         'Mean hours (thousands)': it(r['hours'].mean() / 1000),
                         'DART rate': nm(rate100(r['dart_cases'].sum(), r['hours'].sum()), 2),
                         'TRC rate': nm(rate100(r['trc_cases'].sum(), r['hours'].sum()), 2),
                         'Amazon (%)': nm(100 * r['amazon_ref'].mean()),
                         'Warehousing and electronic shopping (%)': nm(100 * ig.get('warehousing_and_ecommerce', 0)),
                         'Wholesale (%)': nm(100 * ig.get('wholesale', 0)),
                         'Couriers (%)': nm(100 * ig.get('courier', 0))})
    save('table_s6_reference_year', pd.DataFrame(rows), 'Table S6. Covered sites in the reference year')


def ev_cell(r):
    return '%s\n(%s)' % (sg(r['pct']), ci(r['pct_lo'], r['pct_hi']))


def ev_table(e, cols, key):
    ks = sorted({kof(t) for t in e['term']} | {-1})
    rows = []
    for k in ks:
        r = {'Years from the law': sg(k, 0) if k != 0 else '0'}
        for lab, sel in cols:
            d = e[sel & (e['term'] == 'event_%d' % k)]
            r[lab] = '0 (reference)' if k == -1 else (ev_cell(d.iloc[0]) if len(d) else NA)
        rows.append(r)
    return pd.DataFrame(rows)


def s7_events():
    e = pd.read_csv(EST / 'event_studies.csv')
    cov = (e['sample'] == 'covered') & (e['outcome'] == 'dart_cases')
    cols = [('All five laws', cov & (e['stacks'] == 'pooled'))] + [(STATE_NAME[s], cov & (e['stacks'] == s))
                                                                    for s in ORDER]
    save('table_s7a_event_dart', ev_table(e, cols, 'dart'), 'Table S7a. Event study of DART cases by law (%)')
    cols = [(OUTCOME[o], (e['sample'] == 'covered') & (e['outcome'] == o) & (e['stacks'] == 'pooled'))
            for o in ['trc_cases', 'total_dafw_cases', 'total_djtr_cases', 'other_cases', 'total_injuries']]
    save('table_s7b_event_outcomes', ev_table(e, cols, 'out'),
         'Table S7b. Event studies of other outcomes, covered sites, all five laws (%)')
    cols = [('Small uncovered sites', (e['sample'] == 'small_uncovered') & (e['stacks'] == 'pooled')),
            ('Uncovered couriers', (e['sample'] == 'courier') & (e['stacks'] == 'pooled'))]
    save('table_s7c_event_spillovers', ev_table(e, cols, 'spill'),
         'Table S7c. Event studies of DART cases at uncovered sites (%)')
    m = pd.read_csv(EST / 'main_estimates.csv')
    rows = []
    for smp, o in [('covered', 'dart_cases'), ('covered', 'trc_cases'), ('covered', 'total_dafw_cases'),
                   ('covered', 'total_djtr_cases'), ('covered', 'other_cases'), ('covered', 'total_injuries'),
                   ('small_uncovered', 'dart_cases'), ('courier', 'dart_cases')]:
        lab = OUTCOME[o] if smp == 'covered' else {'small_uncovered': 'Small uncovered sites, DART cases',
                                                   'courier': 'Uncovered couriers, DART cases'}[smp]
        r = {'Outcome': lab}
        for s in ['all'] + ORDER:
            hyp = {'covered': ['H1', 'secondary', 'by_stack'], 'small_uncovered': ['H4a', 'by_stack'],
                   'courier': ['H4b', 'by_stack']}[smp]
            d = m[m['hypothesis'].isin(hyp) & (m['sample'] == smp) & (m['outcome'] == o) & (m['stacks'] == s)
                  & (m['term'] == 'treat_post')]
            r['All five laws' if s == 'all' else STATE_NAME[s]] = ev_cell(d.iloc[0]) if len(d) else NA
        rows.append(r)
    save('table_s7d_by_law', pd.DataFrame(rows), 'Table S7d. Change after each law, every outcome (%)')


def check_table(checks, labels, name, title, base=True):
    c = pd.read_csv(ROB / 'checks.csv')
    rows = []
    for ck, ck_lab in [('baseline', 'Baseline')] * base + list(zip(checks, labels)):
        for lab, h, term in HROWS:
            d = c[(c['check'] == ck) & (c['hypothesis'] == h) & (c['term'] == term)]
            if not len(d):
                continue
            r = d.iloc[0]
            rows.append({'Sample or model': ck_lab, 'Estimate': lab, 'Change (%)': sg(r['pct']),
                         '95% interval (%)': ci(r['pct_lo'], r['pct_hi']), 'p, state clusters': pv(r['p_cluster']),
                         'Sites': it(r['n_units']), 'States': it(r['n_clusters'])})
    save(name, pd.DataFrame(rows), title)


def s_checks():
    c = pd.read_csv(ROB / 'checks.csv')
    rows = []
    for lab, h, term in HROWS:
        r = {'Estimate': lab}
        for ck, cl in [('baseline', 'All five laws')] + [('drop_' + s, 'Without ' + STATE_NAME[s]) for s in ORDER]:
            d = c[(c['check'] == ck) & (c['hypothesis'] == h) & (c['term'] == term)]
            r[cl] = '%s\n(p %s)' % (sg(d.iloc[0]['pct']), pv(d.iloc[0]['p_cluster'])) if len(d) else NA
        rows.append(r)
    save('table_s11_drop_one_law', pd.DataFrame(rows), 'Table S11. Estimates without one law at a time (%)')
    check_table(['matched_regime'], ['Comparison states with the same enforcement regime'], 'table_s12_regime',
                'Table S12. Comparison states matched on the enforcement regime')
    check_table(['later_acting'], ['Illinois, Connecticut and Rhode Island as the comparison group'],
                'table_s13_later_acting', 'Table S13. Later-acting states as the comparison group')
    check_table(['drop_2020_2021', 'dart_rate_ols'], ['Without 2020 and 2021', 'DART rate per 100 workers, linear '
                'model, change as a share of the pre-law mean'], 'table_s14_pandemic_rate',
                'Table S14. Without the pandemic years, and the DART rate')
    check_table(['drop_partial'], ['Without partial years'], 'table_s15_partial_years',
                'Table S15. Without the partial first year of each law')
    check_table(['window_2016_2025'], ['Panel from 2016 to 2025'], 'table_s16_window',
                'Table S16. Panel from 2016 to 2025')
    check_table(['balanced', 'placebo_law_2yr'], ['Sites present in every year',
                'Laws dated two years early, post-law years dropped'], 'table_s17_balanced_placebo_date',
                'Table S17. Sites present in every year, and laws dated two years early')
    rc = pd.read_csv(ROB / 'repeated_cross_section.csv')
    rows = []
    for lab, h, term in HROWS:
        d = rc[(rc['hypothesis'] == h) & (rc['term'] == term)]
        if len(d):
            r = d.iloc[0]
            rows.append({'Estimate': lab, 'Change (%)': sg(r['pct']), '95% interval (%)': ci(r['pct_lo'], r['pct_hi']),
                         'p, state clusters': pv(r['p_cluster']), 'Groups of state, industry and size': it(r['n_units']),
                         'Site-years': it(r['n_site_years']), 'States': it(r['n_clusters'])})
    save('table_s17b_repeated_cross_section', pd.DataFrame(rows),
         'Table S17b. Repeated cross-section of state, industry and size groups')
    rows = []
    for ck, lab in [('placebo_naics_all_sizes', 'Warehouse codes outside every NAICS list, all sizes'),
                    ('placebo_naics_100plus', 'Warehouse codes outside every NAICS list, 100 or more employees'),
                    ('placebo_493120_493190_CA_MN', 'Refrigerated and other warehousing, California and Minnesota')]:
        r = c[(c['check'] == ck) & (c['term'] == 'treat_post')].iloc[0]
        rows.append({'Placebo industry': lab, 'Change (%)': sg(r['pct']), '95% interval (%)': ci(r['pct_lo'], r['pct_hi']),
                     'p, state clusters': pv(r['p_cluster']), 'Sites': it(r['n_units']),
                     'States': it(r['n_clusters'])})
    save('table_s18_placebo_industries', pd.DataFrame(rows), 'Table S18. Placebo industries, DART cases')
    check_table(['statewide'], ['Sites covered through the statewide rule of 1,000 employees'],
                'table_s24_statewide', 'Table S24. Sites covered through the statewide employee rule')
    check_table(['amazon_year_fe'], ['With Amazon by year by law fixed effects'], 'table_s26_amazon_year',
                'Table S26. With Amazon by year fixed effects')


def s19_leads():
    L = pd.read_csv(ROB / 'checks_lead_tests.csv')
    lab = {'baseline': 'Baseline', 'matched_regime': 'Matched enforcement regime', 'later_acting': 'Later-acting states',
           'drop_2020_2021': 'Without 2020 and 2021', 'window_2016_2025': 'Panel from 2016 to 2025',
           'balanced': 'Sites present in every year', 'drop_partial': 'Without partial years',
           'statewide': 'Statewide employee rule'}
    rows = []
    for _, r in L.iterrows():
        bad = r['check'] == 'later_acting'
        rows.append({'Sample': lab.get(r['check'], r['check']), 'Hypothesis': r['hypothesis'],
                     'Wald statistic': 'not computed' if bad else nm(r['wald'], 1), 'Leads': it(r['df']),
                     'p, state clusters': 'not computed' if bad else pv(r['p_cluster'])})
    if (INF / 'joint_lead_tests.csv').exists():
        J = pd.read_csv(INF / 'joint_lead_tests.csv')
        for _, r in J.iterrows():
            rows.append({'Sample': 'Baseline, ' + ('randomisation covariance' if 'random' in r['test']
                                                   else 'state cluster covariance'), 'Hypothesis': 'H1',
                         'Wald statistic': nm(r['stat'], 1), 'Leads': it(r['df']),
                         'p, state clusters': pv(r['p'])})
    save('table_s19a_lead_tests', pd.DataFrame(rows), 'Table S19a. Joint tests of the leads')
    if need(INF / 'rambachan_roth.csv'):
        R = pd.read_csv(INF / 'rambachan_roth.csv')
        rows = [{'Covariance': r['covariance'].capitalize(), 'Largest post-law violation relative to pre-law (M)':
                 nm(r['Mbar'], 2), 'Average post-law change (%)': sg(r['theta_pct']),
                 'Identified set (%)': ci(r['bound_lo_pct'], r['bound_hi_pct']),
                 'Robust 95% interval (%)': ci(r['ci_lo_pct'], r['ci_hi_pct'])} for _, r in R.iterrows()]
        save('table_s19b_bounds', pd.DataFrame(rows), 'Table S19b. Bounds under violations of parallel trends')


BUN_SPEC = {'baseline': 'Baseline, interval 0.90 to 1.00, degree 7, national benchmark',
            'window_0.85': 'Interval 0.85 to 1.00', 'window_0.95': 'Interval 0.95 to 1.00',
            'excl_above_0.9_1.1': 'Interval 0.90 to 1.10 excluded', 'degree_5': 'Polynomial of degree 5',
            'degree_9': 'Polynomial of degree 9', 'dart_trigger': 'DART rate in place of the TRC rate',
            'current_year_benchmark': 'Benchmark of the same year', 'state_benchmark': 'State benchmark',
            'placebo_0.6': 'Placebo trigger at 0.6', 'placebo_0.8': 'Placebo trigger at 0.8',
            'placebo_1.2': 'Placebo trigger at 1.2',
            'pre_law_placebo_2018_19_vs_2020_21_CA': 'California, 2018 and 2019 against 2020 and 2021'}


def bunching_table(specs, name, title):
    b = pd.read_csv(BUN / 'bunching_estimates.csv')
    rows = []
    for sp_ in specs:
        d = b[b['spec'] == sp_].set_index('group')
        g = lambda k: d.loc[k, 'change'] if k in d.index else np.nan  # noqa
        rows.append({'Specification': BUN_SPEC[sp_],
                     'California and Minnesota, before': sg(d.loc['trigger_CA_MN', 'b_pre'], 3),
                     'California and Minnesota, after': sg(d.loc['trigger_CA_MN', 'b_post'], 3),
                     'Change, California': sg(g('trigger_CA'), 3), 'Change, Minnesota': sg(g('trigger_MN'), 3),
                     'Change, comparison states': sg(g('comparison_states'), 3),
                     'Change against comparison states': sg(g('DiD_vs_comparison_states'), 3),
                     'Change against New York, Oregon and Washington': sg(g('DiD_vs_no_trigger_NY_OR_WA'), 3),
                     'Change against uncovered sites in California and Minnesota': sg(g('DiD_vs_uncovered_CA_MN'), 3)})
    save(name, pd.DataFrame(rows), title)


def s_bunching():
    bunching_table(['baseline', 'placebo_0.6', 'placebo_0.8', 'placebo_1.2',
                    'pre_law_placebo_2018_19_vs_2020_21_CA'], 'table_s20_bunching_placebo',
                   'Table S20. Excess mass at placebo triggers and in years before the laws')
    bunching_table(['baseline', 'window_0.85', 'window_0.95', 'excl_above_0.9_1.1', 'degree_5', 'degree_9',
                    'dart_trigger', 'current_year_benchmark', 'state_benchmark'], 'table_s21_bunching_specs',
                   'Table S21. Excess mass under other choices of interval, polynomial and benchmark')


def s22_types():
    t = pd.read_csv(ROB / 'case_types_no_trigger.csv')
    j = pd.read_csv(ROB / 'case_types_no_trigger_joint.csv')
    m = pd.read_csv(EST / 'main_estimates.csv')
    cj = pd.read_csv(EST / 'case_type_joint.csv')
    rows = []
    for grp, src, jt in [('California and Minnesota', m[(m['sample'] == 'covered_ca_mn')], cj),
                         ('New York, Oregon and Washington', t, j)]:
        for o in ['total_dafw_cases', 'djtr_other_cases', 'total_djtr_cases', 'other_cases',
                  'dafw_days_cap_per_case', 'djtr_days_cap_per_case']:
            d = src[(src['outcome'] == o) & (src['term'] == 'treat_post')]
            if not len(d):
                continue
            r = d.iloc[0]
            rows.append({'States': grp, 'Outcome': OUTCOME[o], 'Change (%)': sg(r['pct']),
                         '95% interval (%)': ci(r['pct_lo'], r['pct_hi']), 'p, state clusters': pv(r['p_cluster'])})
        for _, r in jt.iterrows():
            a, b_ = r['contrast'].split(' minus ')
            rows.append({'States': grp, 'Outcome': '%s against %s' % (OUTCOME[a], OUTCOME[b_]),
                         'Change (%)': sg(pct(r['diff'])),
                         '95% interval (%)': ci(pct(r['diff'] - 1.96 * r['se']), pct(r['diff'] + 1.96 * r['se'])),
                         'p, state clusters': pv(r['p_cluster'])})
    m2 = m[(m['hypothesis'] == 'H3b_days_check') & (m['term'] == 'treat_post')]
    for _, r in m2.iterrows():
        rows.append({'States': 'California and Minnesota, site-years over the day cap dropped',
                     'Outcome': OUTCOME[r['outcome']], 'Change (%)': sg(r['pct']),
                     '95% interval (%)': ci(r['pct_lo'], r['pct_hi']), 'p, state clusters': pv(r['p_cluster'])})
    save('table_s22_case_types', pd.DataFrame(rows), 'Table S22. Case types and days per case by trigger rule')


def s23_composition():
    de = pd.read_csv(COMP / 'density_exit.csv')
    rows = []
    for o, lab in [('density_below_threshold', 'Sites just below the size threshold'),
                   ('exit_next_year', 'Sites that leave the data the next year')]:
        d = de[de['outcome'] == o].set_index('stack')
        r = {'Outcome (percentage points)': lab}
        for s in ['pooled'] + ORDER:
            r['All five laws' if s == 'pooled' else STATE_NAME[s]] = sg(d.loc[s, 'estimate_pp'], 2) \
                if s in d.index else NA
        p = d.loc['pooled']
        r['p, randomisation'] = pv(p['p_ri'])
        r['Change found with 80% power'] = sg(p['change_80_power_pp'], 2)
        r['Pre-law mean, covered sites (%)'] = nm(p['treated_pre_mean_pct'])
        rows.append(r)
    if (COMP / 'log_outcomes.csv').exists():
        lo = pd.read_csv(COMP / 'log_outcomes.csv')
        for _, p in lo.iterrows():
            r = {'Outcome (percentage points)': {'log_employees': 'Employees (%)', 'log_hours': 'Hours worked (%)'}
                 .get(p['outcome'], p['outcome'])}
            for s in ['pooled'] + ORDER:
                r['All five laws' if s == 'pooled' else STATE_NAME[s]] = sg(p['pct']) if s == 'pooled' else NA
            r['p, randomisation'] = pv(p['p_ri'])
            r['Change found with 80% power'] = sg(p['change_80_power_pct'])
            r['Pre-law mean, covered sites (%)'] = NA
            rows.append(r)
    save('table_s23_density_exit', pd.DataFrame(rows), 'Table S23. Site size, exit and employment')


def s_inference():
    if not need(INF / 'inference_summary.csv'):
        return
    T = pd.read_csv(INF / 'inference_summary.csv')
    lab = {'H1': 'H1, covered sites', 'H2a': 'H2a, Amazon sites against other covered sites',
           'H2b': 'H2b, warehousing and electronic shopping against wholesale', 'H3a': 'H3a, excess mass',
           'H3b': 'H3b, DJTR and other cases against DAFW cases', 'H3b_days': 'Days away per DAFW case',
           'H4a': 'H4a, small uncovered sites', 'H4b': 'H4b, uncovered couriers'}
    order = ['H1', 'H2a', 'H2b', 'H3a', 'H3b', 'H3b_days', 'H4a', 'H4b']
    T = T.set_index('hypothesis').loc[[h for h in order if h in T['hypothesis'].values]].reset_index()
    rows = []
    for _, r in T.iterrows():
        rows.append({'Estimate': lab[r['hypothesis']],
                     'Change': sg(r['coef'], 3) if r['hypothesis'] == 'H3a' else sg(r['pct']),
                     'p, state clusters': pv(r['p_cluster']), 'p, randomisation': pv(r['p_ri']),
                     'p, Conley and Taber': pv(r.get('p_conley_taber')), 'p, Ferman and Pinto': pv(r.get('p_ferman_pinto')),
                     'p, wild score bootstrap': pv(r.get('p_wild_score')),
                     'p, Holm': pv(r['p_holm']) if not pd.isna(r.get('p_holm')) else 'not in the family',
                     'Draws': it(r['ri_draws'])})
    save('table_s9_p_values', pd.DataFrame(rows), 'Table S9. p-values under each method of inference')
    rows = []
    for _, r in T.iterrows():
        h3a = r['hypothesis'] == 'H3a'
        rows.append({'Estimate': lab[r['hypothesis']], 'Draws': it(r['ri_draws']),
                     'Standard deviation of placebo estimates': nm(r['ri_sd'], 4),
                     'Fall found with 80% power (%)': NA if h3a else sg(-r['fall_80_power_pct']),
                     'Rise found with 80% power (%)': (sg(r['rise_80_power_pct'], 3) + ' excess mass') if h3a
                     else sg(r['rise_80_power_pct']),
                     'Estimate (%)': (sg(r['coef'], 3) + ' excess mass') if h3a else sg(r['pct'])})
    save('table_s10a_power', pd.DataFrame(rows), 'Table S10a. Placebo distributions and power')
    if (INF / 'placebo_by_state.csv').exists():
        P = pd.read_csv(INF / 'placebo_by_state.csv')
        M = pd.read_csv(EST / 'main_estimates.csv')
        rows = []
        for st in ['CA', 'NY', 'MN', 'WA', 'OR']:
            c = P.loc[(P['hypothesis'] == 'H1') & (P['stack'] == st) & (P['term'] == 'treat_post'), 'coef'].values
            b = float(M.loc[(M['hypothesis'] == 'by_stack') & (M['sample'] == 'covered') & (M['outcome'] == 'dart_cases')
                            & (M['stacks'] == st) & (M['term'] == 'treat_post'), 'coef'].iloc[0])
            rows.append({'State law': STATE_NAME[st], 'Comparison states given a placebo law': it(len(c)),
                         'Estimate for the state with the law (%)': sg(100 * (np.exp(b) - 1)),
                         'Placebo estimates, 2.5th percentile (%)': sg(100 * (np.exp(np.percentile(c, 2.5)) - 1)),
                         'Placebo estimates, median (%)': sg(100 * (np.exp(np.median(c)) - 1)),
                         'Placebo estimates, 97.5th percentile (%)': sg(100 * (np.exp(np.percentile(c, 97.5)) - 1)),
                         'Share of placebo estimates at least as far from zero': nm(np.mean(np.abs(c) >= abs(b)), 3)})
        save('table_s10b_placebo_states', pd.DataFrame(rows),
             'Table S10b. H1 estimate for each state law against placebo laws given to comparison states')


def s8_alternatives():
    if not need(ROB / 'alternative_estimators.csv'):
        return
    A = pd.read_csv(ROB / 'alternative_estimators.csv')
    lab = {'stacked_ppml_all_pre_years': 'Stacked Poisson, against every pre-law year (baseline)',
           'stacked_ppml_reference_year': 'Stacked Poisson, against the reference year',
           'sun_abraham_2021': 'Sun and Abraham (2021)',
           'borusyak_jaravel_spiess_2024_poisson': 'Borusyak et al. (2024), Poisson imputation',
           'callaway_santanna_2021_rate': 'Callaway and Sant\u2019Anna (2021), DART rate',
           'callaway_santanna_2021_rate_hours_weighted': 'Callaway and Sant\u2019Anna (2021), DART rate weighted by hours'}
    hl = {'H1': 'H1, covered sites', 'H4a': 'H4a, small uncovered sites', 'H4b': 'H4b, uncovered couriers'}
    rows = [{'Estimate': hl[r['hypothesis']], 'Estimator': lab[r['estimator']], 'Change (%)': sg(r['pct']),
             '95% interval (%)': ci(r['pct_lo'], r['pct_hi']),
             'Change in DART cases per 100 full-time workers': NA if pd.isna(r['att_rate_points']) else sg(r['att_rate_points'], 2),
             'Interval from': 'State clusters' if r['se_type'] == 'state cluster'
             else 'Bootstrap of states within each stack, 499 draws'}
            for _, r in A.iterrows()]
    save('table_s8_estimators', pd.DataFrame(rows), 'Table S8. Other difference-in-differences estimators')


def s29_site_trends():
    if not need(ROB / 'site_trends.csv'):
        return
    T = pd.read_csv(ROB / 'site_trends.csv')
    S = pd.read_csv(ROB / 'site_trends_summary.csv') if (ROB / 'site_trends_summary.csv').exists() else None
    models = [('ppml_same_sites', 'Poisson, DART cases, site fixed effects only'),
              ('ppml_site_trend', 'Poisson, DART cases, with a linear trend for every site'),
              ('ols_rate_same_sites', 'Least squares, DART rate, site fixed effects only'),
              ('ols_rate_site_trend', 'Least squares, DART rate, with a linear trend for every site')]
    rows = []

    def row(panel, est_lab, mod_lab, r, p_ri=NA):
        return {'Panel': panel, 'Estimate': est_lab, 'Model': mod_lab, 'Change (%)': sg(r['pct']),
                '95% interval (%)': ci(r['pct_lo'], r['pct_hi']), 'p, state clusters': pv(r['p_cluster']),
                'p, randomisation': p_ri, 'Sites': it(r['n_units']), 'Treated sites': it(r['n_treated_units']),
                'States': it(r['n_clusters'])}

    for lab, h, term in HROWS:
        for mk, ml in models:
            d = T[(T['model'] == mk) & (T['hypothesis'] == h) & (T['stacks'] == 'all') & (T['term'] == term)]
            if not len(d):
                continue
            p_ri = NA
            if S is not None and 'p_ri' in S.columns:
                q = S[(S['hypothesis'] == h) & (S['model'] == mk)]
                if len(q) and term == HSPEC_TERM.get(h) and pd.notna(q.iloc[0].get('p_ri')):
                    p_ri = pv(q.iloc[0]['p_ri'])
            rows.append(row('A. All five laws', lab, ml, d.iloc[0], p_ri))
    for s in ORDER:
        for mk, ml in models[:2]:
            d = T[(T['model'] == mk) & (T['hypothesis'] == 'H1') & (T['stacks'] == s) & (T['term'] == 'treat_post')]
            if len(d):
                r = d.iloc[0].copy()
                r['p_cluster'] = np.nan      # one treated state, so state-clustered p-values are not reported
                rows.append(row('B. H1 for every law alone', 'H1, covered sites, ' + STATE_NAME[s], ml, r))
    save('table_s29_site_trends', pd.DataFrame(rows), 'Table S29. With a linear trend for every site')


HSPEC_TERM = {'H1': 'treat_post', 'H2a': 'treat_post_x_amazon', 'H2b': 'treat_post_x_warehousing',
              'H4a': 'treat_post', 'H4b': 'treat_post'}


def run_tables():
    TAB.mkdir(parents=True, exist_ok=True)
    ref = ref_rows()
    table1(ref)
    table2()
    table3()
    s1_statutes()
    s2_naics()
    s_existing()
    s6_balance(ref)
    s7_events()
    s8_alternatives()
    s_inference()
    s_checks()
    s19_leads()
    s_bunching()
    s22_types()
    s23_composition()
    s29_site_trends()
    R = pd.DataFrame(REG)
    R.to_csv(TAB / 'index.csv', index=False)
    print(R.to_string(index=False))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'figures'
    {'figures': run_figures, 'tables': run_tables}[stage]()
