"""Parse the OSHA ITA Form 300A files for 2016 to 2025 into one establishment-year file.

Keeps every row in the core industries (NAICS 423, 424, 4541, 492, 493) plus every row in any other
industry that shares an ITA establishment identifier, an EIN and ZIP code, or a street address and ZIP
code with a core-industry row in any year, so that a site whose NAICS code changes stays in the data.
Flags the pre-specified cleaning rule (positive employment, positive hours, 500 to 4,000 hours per employee)
without dropping rows. Run from the project folder with python3 -I code/04_parse_ita.py.
"""
import io, re, sys, json, zipfile, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data_raw' / 'ita_summary'
OUT = ROOT / 'data'
LOG = ROOT / 'output' / 'logs'
LOG.mkdir(parents=True, exist_ok=True)

FILES = {
    2016: 'ITA_Data_CY_2016.zip', 2017: 'ITA_Data_CY_2017.zip', 2018: 'ITA_Data_CY_2018.zip',
    2019: 'ITA_Data_CY_2019.zip', 2020: 'ITA-Data-CY-2020.zip', 2021: 'ITA-data-cy2021.zip',
    2022: 'ITA-data-cy2022.zip', 2023: 'ITA_300A_Summary_Data_2023_through_12-31-2024.zip',
    2024: 'ITA_300A_Summary_Data_2024_through_12-31-2025.zip',
    2025: 'ITA_300A_Summary_Data_2025_through_08-31-2026.csv',
}
CORE = ('423', '424', '4541', '492', '493')
NUM = ['annual_average_employees', 'total_hours_worked', 'total_deaths', 'total_dafw_cases',
       'total_djtr_cases', 'total_other_cases', 'total_dafw_days', 'total_djtr_days', 'total_injuries',
       'total_skin_disorders', 'total_respiratory_conditions', 'total_poisonings', 'total_hearing_loss',
       'total_other_illnesses']
TXT = ['id', 'establishment_id', 'establishment_name', 'company_name', 'ein', 'street_address', 'city',
       'state', 'zip_code', 'naics_code', 'naics_year', 'industry_description', 'establishment_type',
       'size', 'no_injuries_illnesses', 'created_timestamp', 'change_reason', 'year_filing_for']

UNIT = {'STE', 'SUITE', 'UNIT', 'APT', 'BLDG', 'BUILDING', 'FL', 'FLOOR', 'RM', 'ROOM', 'DOCK', 'DOOR',
        'BAY', 'DEPT', 'SPC', 'SPACE', 'LOT', 'PMB', 'NO'}
ABBR = {'STREET': 'ST', 'AVENUE': 'AVE', 'AV': 'AVE', 'ROAD': 'RD', 'DRIVE': 'DR', 'BOULEVARD': 'BLVD',
        'PARKWAY': 'PKWY', 'PKY': 'PKWY', 'HIGHWAY': 'HWY', 'LANE': 'LN', 'COURT': 'CT', 'PLACE': 'PL',
        'CIRCLE': 'CIR', 'TERRACE': 'TER', 'TRAIL': 'TRL', 'WAY': 'WAY', 'EXPRESSWAY': 'EXPY',
        'FREEWAY': 'FWY', 'TURNPIKE': 'TPKE', 'CENTER': 'CTR', 'CENTRE': 'CTR', 'SQUARE': 'SQ',
        'NORTH': 'N', 'SOUTH': 'S', 'EAST': 'E', 'WEST': 'W', 'NORTHEAST': 'NE', 'NORTHWEST': 'NW',
        'SOUTHEAST': 'SE', 'SOUTHWEST': 'SW', 'FIRST': '1ST', 'SECOND': '2ND', 'THIRD': '3RD',
        'MOUNT': 'MT', 'SAINT': 'ST', 'FORT': 'FT', 'ROUTE': 'RT', 'RTE': 'RT', 'COUNTY': 'CO',
        'INDUSTRIAL': 'IND', 'POINT': 'PT'}
LEGAL = {'LLC', 'L', 'C', 'INC', 'INCORPORATED', 'CORP', 'CORPORATION', 'CO', 'COMPANY', 'LTD',
         'LIMITED', 'LP', 'LLP', 'PLLC', 'PC', 'THE', 'DBA', 'OF', 'AND', 'USA', 'US', 'NA', 'HOLDINGS'}
AMAZON = re.compile(r'AMAZON|AMZN|GOLDEN STATE FC', re.I)


def read_year(year):
    p = RAW / FILES[year]
    if p.suffix == '.zip':
        z = zipfile.ZipFile(p)
        member = [i for i in z.infolist() if i.filename.lower().endswith('.csv')][0]
        f = z.open(member)
    else:
        f = open(p, 'rb')
    df = pd.read_csv(io.TextIOWrapper(f, encoding='utf-8-sig', errors='replace', newline=''),
                     dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={'date_submitted': 'created_timestamp', 'year_of_filing': 'year_filing_for'})
    for c in TXT + NUM:
        if c not in df.columns:
            df[c] = ''
    df = df[TXT + NUM].copy()
    df['file_year'] = year
    return df


def zip5(s):
    d = s.str.replace(r'\D', '', regex=True)
    d = d.where(~d.str.len().isin([8]), d.str.zfill(9))
    d = d.where(~d.str.len().isin([3, 4]), d.str.zfill(5))
    return d.str[:5].where(d.str.len() >= 5, '')


def norm_addr(s):
    s = re.sub(r'[^A-Z0-9 ]', ' ', s.upper())
    out = []
    for t in s.split():
        if t in UNIT:
            break
        out.append(ABBR.get(t, t))
    return ' '.join(out)


def norm_name(s):
    s = re.sub(r'[^A-Z0-9 ]', ' ', s.upper().replace('&', ' AND '))
    return ' '.join(t for t in s.split() if t not in LEGAL)


def main():
    frames, s3 = [], []
    for year in FILES:
        df = read_year(year)
        n0 = len(df)
        yrs = df['year_filing_for'].str.replace(r'\.0+$', '', regex=True)
        bad_year = int((yrs != str(year)).sum())
        for c in NUM:
            df[c] = pd.to_numeric(df[c].str.replace(',', '', regex=False), errors='coerce')
        df['naics6'] = df['naics_code'].str.replace(r'\D', '', regex=True).str[:6]
        df['state'] = df['state'].str.strip().str.upper()
        df['zip5'] = zip5(df['zip_code'])
        e = df['ein'].str.replace(r'\D', '', regex=True)
        e = e.where(e.str.len() != 8, e.str.zfill(9))
        df['ein9'] = e.where((e.str.len() == 9) & ~e.str.fullmatch(r'(\d)\1{8}|123456789'), '')
        df['addr_norm'] = df['street_address'].map(norm_addr)
        df['house_no'] = df['addr_norm'].str.extract(r'^(\d+)', expand=False).fillna('')
        df['name_norm'] = df['establishment_name'].map(norm_name)
        df['company_norm'] = df['company_name'].map(norm_name)
        df['amazon'] = (df['company_name'] + ' ' + df['establishment_name']).str.contains(AMAZON)
        ts = pd.to_datetime(df['created_timestamp'], errors='coerce', format='mixed')
        ts2 = pd.to_datetime(df['created_timestamp'], errors='coerce', format='%d%b%y:%H:%M:%S')
        df['ts'] = ts.fillna(ts2)
        n_ts_missing = int(df['ts'].isna().sum())
        df['rowid'] = pd.to_numeric(df['id'], errors='coerce')
        # Within-year duplicates of one ITA establishment: keep the latest submission.
        df = df.sort_values(['establishment_id', 'ts', 'rowid'], na_position='first')
        has_id = df['establishment_id'].str.len() > 0
        dup = has_id & df.duplicated(['establishment_id'], keep='last')
        n_dup = int(dup.sum())
        df = df[~dup].copy()
        core = df['naics6'].str.startswith(CORE)
        s3.append({'year': year, 'rows_in_file': n0, 'year_field_mismatch': bad_year,
                   'submission_time_unparsed': n_ts_missing, 'duplicate_establishment_rows_dropped': n_dup, 'rows_after_dedup': len(df),
                   'core_industry_rows': int(core.sum()),
                   'ein_filled_core': int((df.loc[core, 'ein9'] != '').sum()),
                   'establishment_id_filled_core': int((df.loc[core, 'establishment_id'] != '').sum())})
        frames.append(df)
        print(year, s3[-1], flush=True)

    allr = pd.concat(frames, ignore_index=True)
    core = allr['naics6'].str.startswith(CORE)
    k_id = set(allr.loc[core & (allr['establishment_id'] != ''), 'establishment_id'])
    ez = allr['ein9'] + '|' + allr['zip5']
    az = allr['addr_norm'] + '|' + allr['zip5']
    k_ez = set(ez[core & (allr['ein9'] != '') & (allr['zip5'] != '')])
    k_az = set(az[core & (allr['addr_norm'] != '') & (allr['zip5'] != '')])
    linked = (allr['establishment_id'].isin(k_id) & (allr['establishment_id'] != '')) | \
             (ez.isin(k_ez) & (allr['ein9'] != '')) | (az.isin(k_az) & (allr['addr_norm'] != ''))
    keep = core | linked
    out = allr[keep].copy()
    out['core_industry'] = core[keep]

    hpe = out['total_hours_worked'] / out['annual_average_employees']
    out['hours_per_employee'] = hpe
    out['clean'] = (out['annual_average_employees'] > 0) & (out['total_hours_worked'] > 0) & \
                   hpe.between(500, 4000)
    for c in ['total_deaths', 'total_dafw_cases', 'total_djtr_cases', 'total_other_cases']:
        out['clean'] &= out[c].notna() & (out[c] >= 0)
    out['row_key'] = out['file_year'].astype(str) + '_' + out['id']
    assert out['row_key'].is_unique
    out = out.drop(columns=['ts'])
    out.to_parquet(OUT / 'ita_rows_2016_2025.parquet', index=False)

    by = out.groupby('file_year')
    for r in s3:
        g = by.get_group(r['year'])
        r['rows_kept_core'] = int(g['core_industry'].sum())
        r['rows_kept_other_industry_linked'] = int((~g['core_industry']).sum())
        r['core_rows_failing_cleaning'] = int((g['core_industry'] & ~g['clean']).sum())
    pd.DataFrame(s3).to_csv(LOG / 'parse_ita_by_year.csv', index=False)
    print('rows written', len(out), 'core', int(out['core_industry'].sum()))


if __name__ == '__main__':
    main()
