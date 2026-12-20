"""Parse the ITA case detail files (Form 300 and 301) for 2023 to 2025 and link every case to a panel site.

A case is kept when the establishment identifier and filing year match a Form 300A row in
data/ita_rows_2016_2025.parquet. The 2023 file codes nature and event with OIICS 2.01 and the 2024 file with
OIICS 3.0, both as codes that OSHA predicts from the narratives. The 2025 file has no codes. Overexertion
cases (OIICS event division 7, overexertion and bodily reaction, in both versions) are therefore also
classified from the narratives with one keyword rule for all three years, and the rule is checked against
the predicted codes in 2023 and 2024.
Writes data/cases_2023_2025.parquet, data/cases_site_year.parquet, output/tables/case_coverage.csv,
output/tables/case_text_rule_check.csv and output/tables/table_s25_overexertion_share.csv.
"""
import pathlib
import re
import warnings
import zipfile
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TAB = ROOT / 'output' / 'tables'
RAW = ROOT / 'data_raw' / 'ita_case'
FILES = {
    2023: ('zip', RAW / 'ITA_Case_Detail_Data_2023_through_12-31-2023OIICS.zip'),
    2024: ('zip', RAW / 'ITA_Case_Detail_Data_2024_through_12-31-2025.zip'),
    2025: ('csv', RAW / 'ITA_Case_Detail_Data_2025_through_08-31-2026.csv'),
}
KEEP = ['id', 'establishment_id', 'year', 'case_number', 'date_of_incident', 'incident_outcome',
        'dafw_num_away', 'djtr_num_tr', 'type_of_incident', 'soc_code', 'nature_code_pred', 'event_code_pred',
        'part_code_pred', 'source_code_pred']
TEXT = ['new_nar_what_happened', 'new_nar_before_incident', 'new_nar_injury_illness', 'new_incident_description',
        'new_nar_object_substance']

# Keyword rule for overexertion and bodily reaction. An exertion word in any narrative marks the case, unless
# the narrative names a contact or fall event.
EXERT = re.compile(r'\b(lift\w*|lower(ed|ing)|push\w*|pull(ed|ing)?|carr(y|ied|ying)|twist\w*|bend\w*|bent|'
                   r'reach\w*|overexert\w*|repetit\w*|strain\w*|sprain\w*|tweak\w*|throw\w*|toss\w*|stack\w*|'
                   r'load(ed|ing)|unload\w*|stoop\w*|kneel\w*|squat\w*|turn(ed|ing) (his|her|their)|'
                   r'awkward\w*|heavy|scann\w*|pick(ed|ing)|grab\w*|hernia\w*|carpal|tendin\w*)\b', re.I)
CONTACT = re.compile(r'\b(fell|fall\w*|slip\w*|trip\w*|struck|strike|hit|cut|lacerat\w*|caught|crush\w*|'
                     r'pinch\w*|smash\w*|dropped on|ran over|run over|collid\w*|burn\w*|bit|bite|stung|'
                     r'puncture\w*|amputat\w*|fractur\w*|bump\w*|stepped on|rolled over)\b', re.I)


def norm_id(s):
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def parse_dates(s):
    out = pd.Series(pd.NaT, index=s.index)
    for fmt in ('%m/%d/%Y', '%d%b%Y', '%Y-%m-%d'):
        miss = out.isna()
        if not miss.any():
            break
        out[miss] = pd.to_datetime(s[miss], format=fmt, errors='coerce')
    return out


summ = pd.read_parquet(DATA / 'ita_rows_2016_2025.parquet', columns=['establishment_id', 'file_year', 'row_key'])
summ = summ[summ.file_year >= 2023]
summ['establishment_id'] = norm_id(summ['establishment_id'])
assert not summ.duplicated(['establishment_id', 'file_year']).any()
keys = set(zip(summ.establishment_id, summ.file_year))

parts, counts = [], []
for year, (kind, path) in FILES.items():
    if kind == 'zip':
        z = zipfile.ZipFile(path)
        handle = z.open(z.namelist()[0])
    else:
        handle = open(path, 'rb')
    n_all = n_keep = 0
    reader = pd.read_csv(handle, dtype=str, chunksize=200_000, encoding='latin-1', keep_default_na=False)
    for ch in reader:
        ch.columns = [c.strip().lower() for c in ch.columns]
        ch = ch.rename(columns={'year_filing_for': 'year', 'year_of_filing': 'year'})
        ch['establishment_id'] = norm_id(ch['establishment_id'])
        ch['year'] = pd.to_numeric(ch['year'], errors='coerce')
        n_all += len(ch)
        m = [(e, y) in keys for e, y in zip(ch['establishment_id'], ch['year'])]
        ch = ch[m]
        n_keep += len(ch)
        for c in KEEP + TEXT:
            if c not in ch:
                ch[c] = ''
        txt = ch[TEXT].apply(lambda col: col.str.strip()).agg(' '.join, axis=1)
        ch = ch[KEEP].copy()
        ch['exert_text'] = txt.str.contains(EXERT) & ~txt.str.contains(CONTACT)
        ch['text_len'] = txt.str.len()
        parts.append(ch)
    counts.append(dict(year=year, case_rows=n_all, kept=n_keep))
    print(year, n_all, n_keep, flush=True)

c = pd.concat(parts, ignore_index=True)
c['year'] = c['year'].astype(int)
for col in ('incident_outcome', 'type_of_incident', 'dafw_num_away', 'djtr_num_tr'):
    c[col] = pd.to_numeric(c[col], errors='coerce')
c['date_of_incident'] = parse_dates(c['date_of_incident'])
c['incident_month'] = c['date_of_incident'].dt.month
for col in ('nature_code_pred', 'event_code_pred', 'part_code_pred', 'source_code_pred'):
    c[col] = c[col].str.strip().str.replace(r'\.0$', '', regex=True)
c['coded'] = c['event_code_pred'].ne('')
c['exert_code'] = np.where(c['coded'], c['event_code_pred'].str[:1].eq('7'), np.nan)
soft = np.where(c['year'] == 2023, c['nature_code_pred'].isin(['12', '27']),
                c['nature_code_pred'].isin(['14', '27']))
c['msd_code'] = np.where(c['coded'], (c['event_code_pred'].str[:1].eq('7') & soft), np.nan)
c = c.merge(summ.rename(columns={'file_year': 'year'}), on=['establishment_id', 'year'], how='left')
links = pd.read_parquet(DATA / 'site_links.parquet', columns=['row_key', 'site_id'])
c = c.merge(links, on='row_key', how='left')
assert c['site_id'].notna().all()
c.to_parquet(DATA / 'cases_2023_2025.parquet', index=False)

# Check of the keyword rule against the predicted codes
chk = []
for y in (2023, 2024):
    g = c[(c.year == y) & c.coded]
    t, p = g['exert_code'].astype(bool), g['exert_text']
    chk.append(dict(year=y, cases=len(g), code_share=t.mean(), text_share=p.mean(),
                    agreement=(t == p).mean(), sensitivity=p[t].mean(), specificity=(~p[~t]).mean()))
chk = pd.DataFrame(chk)
chk.to_csv(TAB / 'case_text_rule_check.csv', index=False)
print(chk.round(3).to_string())

# Site-year aggregates and coverage against the Form 300A counts
c['n_dafw'] = c.incident_outcome.eq(2)
c['n_djtr'] = c.incident_outcome.eq(3)
c['n_other'] = c.incident_outcome.eq(4)
c['n_death'] = c.incident_outcome.eq(1)
agg = c.groupby('row_key').agg(case_rows=('id', 'size'), case_dafw=('n_dafw', 'sum'), case_djtr=('n_djtr', 'sum'),
                               case_other=('n_other', 'sum'), case_death=('n_death', 'sum'),
                               case_exert_text=('exert_text', 'sum'), case_coded=('coded', 'sum'),
                               case_exert_code=('exert_code', 'sum'), case_msd_code=('msd_code', 'sum'),
                               case_days_away=('dafw_num_away', 'sum'), case_days_transfer=('djtr_num_tr', 'sum'))
rk = pd.read_parquet(DATA / 'site_links.parquet', columns=['row_key', 'site_id'])
ita = pd.read_parquet(DATA / 'ita_rows_2016_2025.parquet', columns=['row_key', 'file_year', 'state', 'naics6',
                                                                    'annual_average_employees', 'clean',
                                                                    'core_industry'])
ita = ita[ita.file_year >= 2023].merge(agg, left_on='row_key', right_index=True, how='left')
panel_keys = pd.read_parquet(DATA / 'panel_site_year.parquet', columns=['year', 'site_id', 'trc_cases'])
ita = ita.merge(rk, on='row_key').merge(panel_keys.rename(columns={'year': 'file_year'}),
                                        on=['site_id', 'file_year'], how='left')
ita[['row_key', 'site_id', 'file_year'] + list(agg.columns)].rename(columns={'file_year': 'year'}).to_parquet(
    DATA / 'cases_site_year.parquet', index=False)

grp = np.select([ita.state.isin(['CA', 'MN', 'NY', 'OR', 'WA'])], [ita.state], 'other')
ita['state_group'] = grp
ita['size_band'] = pd.cut(ita.annual_average_employees, [-1, 99, 249, np.inf], labels=['under 100', '100 to 249',
                                                                                      '250 or more'])
ita['has_cases'] = ita.case_rows.fillna(0) > 0
cv = ita[ita.clean & ita.core_industry & (ita.trc_cases > 0)]
cover = cv.groupby(['file_year', 'size_band'], observed=True).agg(
    sites_with_cases_in_300a=('row_key', 'size'), share_with_case_rows=('has_cases', 'mean'),
    case_rows=('case_rows', 'sum'), cases_in_300a=('trc_cases', 'sum')).reset_index()
cover['case_rows_per_300a_case'] = cover.case_rows / cover.cases_in_300a
cover.to_csv(TAB / 'case_coverage.csv', index=False)
print(cover.round(3).to_string())

# Table S25, share of cases classified as overexertion, sites with 100 or more employees in the core industries
s = ita[ita.clean & ita.core_industry & (ita.annual_average_employees >= 100) & ita.has_cases]
t25 = s.groupby(['state_group', 'file_year']).agg(sites=('row_key', 'size'), cases=('case_rows', 'sum'),
                                                  exert_text=('case_exert_text', 'sum'),
                                                  coded=('case_coded', 'sum'), exert_code=('case_exert_code', 'sum'),
                                                  msd_code=('case_msd_code', 'sum')).reset_index()
t25['share_exert_text'] = t25.exert_text / t25.cases
t25['share_exert_code'] = np.where(t25.coded > 0, t25.exert_code / t25.coded.where(t25.coded > 0), np.nan)
t25['share_msd_code'] = np.where(t25.coded > 0, t25.msd_code / t25.coded.where(t25.coded > 0), np.nan)
t25.to_csv(TAB / 'table_s25_overexertion_share.csv', index=False)
print(t25.round(3).to_string())
pd.DataFrame(counts).to_csv(TAB / 'case_file_counts.csv', index=False)
