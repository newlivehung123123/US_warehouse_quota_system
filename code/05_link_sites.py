"""Link ITA establishment-year rows into sites across 2016 to 2025.

Four stages, applied in order, each adding links to the previous stage (union-find with a rule that no
site may hold two rows from the same year):
  1. ITA establishment identifier, within one state.
  2. EIN and five-digit ZIP code, using only keys that identify one row in each year.
  3. Normalised street address and ZIP code, using only keys that identify one row in each year,
     with a house number, and not a post office box. A link between rows in different industry classes
     (defined in stage 4) needs company names that agree (token-sort ratio of 85 or more), so that two employers
     at one address in different years stay apart.
  4. Fuzzy match of name and address among rows with the same house number, blocked on ZIP code and,
     separately, on state and city: address similarity of 85 or more (token-set ratio), the same
     industry class (three-digit NAICS, with 493, 454 and 455 as one class and 423 and 424 as another),
     and establishment-name similarity of 80 or more (best token-set ratio of establishment name against
     establishment or company name; company against company only when an establishment name is empty).
     Best pairs first.
Writes data/site_links.parquet (row_key, site id after every stage) and output/logs/link_stage_counts.csv.
"""
import pathlib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'data'
LOG = ROOT / 'output' / 'logs'


class UF:
    def __init__(self, years):
        self.p = np.arange(len(years))
        self.mask = (1 << (years - 2016)).astype(np.int64)
        self.n_conflict = 0

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.mask[ra] & self.mask[rb]:
            self.n_conflict += 1
            return False
        if ra > rb:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.mask[ra] |= self.mask[rb]
        return True

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def chain_edges(df, key):
    """Edges between consecutive years of rows that share a key, for keys unique within every year."""
    s = df[df[key] != ''][[key, 'file_year', 'ix']]
    s = s[~s.duplicated([key, 'file_year'], keep=False)]
    s = s.sort_values([key, 'file_year'])
    same = s[key].values[1:] == s[key].values[:-1]
    a, b = s['ix'].values[:-1][same], s['ix'].values[1:][same]
    gap = s['file_year'].values[1:][same] - s['file_year'].values[:-1][same]
    o = np.argsort(gap, kind='stable')
    return a[o], b[o]


def same_employer(d, a, b, cut):
    ca, cb = d['company_norm'].values[a], d['company_norm'].values[b]
    return np.array([(x != '' and y != '' and fuzz.token_sort_ratio(x, y) >= cut) for x, y in zip(ca, cb)],
                    dtype=bool)


def industry_class(d):
    """Three-digit NAICS code, with warehousing, electronic shopping and the 2022 retail codes that replaced
    electronic shopping (493, 454 and 455) in one class and merchant wholesale (423 and 424) in another."""
    n3 = d['naics6'].str[:3]
    return np.where(n3.isin(['493', '454', '455']), 'W', np.where(n3.isin(['423', '424']), 'H', n3))


def guard(d, a, b, cut=85):
    k = industry_class(d)
    return (k[a] == k[b]) | same_employer(d, a, b, cut)


def fuzzy_pairs(df, block):
    s = df[(df['house_no'] != '') & (df[block[0]] != '')][block + ['house_no', 'ix']]
    s = s.merge(s, on=block + ['house_no'], suffixes=('_a', '_b'))
    s = s[s['ix_a'] < s['ix_b']]
    return s[['ix_a', 'ix_b']]


def main():
    d = pd.read_parquet(OUT / 'ita_rows_2016_2025.parquet',
                        columns=['row_key', 'file_year', 'state', 'city', 'establishment_id', 'ein9',
                                 'zip5', 'addr_norm', 'house_no', 'name_norm', 'company_norm', 'naics6'])
    d['ix'] = np.arange(len(d))
    d['city'] = d['city'].str.upper().str.replace(r'[^A-Z ]', '', regex=True).str.strip()
    years = d['file_year'].values.astype(int)
    uf = UF(years)
    stats = []

    # Stage 1. Establishment identifier within one state.
    d['id_state'] = np.where(d['establishment_id'] != '', d['establishment_id'] + '|' + d['state'], '')
    a, b = chain_edges(d, 'id_state')
    n = sum(uf.union(x, y) for x, y in zip(a, b))
    lab1 = uf.labels()
    stats.append({'stage': 'identifier', 'candidate_edges': len(a), 'links_added': n,
                  'conflicts': uf.n_conflict, 'sites': len(np.unique(lab1))})
    print(stats[-1], flush=True)

    # Stage 2. EIN and ZIP code.
    d['ein_zip'] = np.where((d['ein9'] != '') & (d['zip5'] != ''), d['ein9'] + '|' + d['zip5'], '')
    a, b = chain_edges(d, 'ein_zip')
    c0 = uf.n_conflict
    n = sum(uf.union(x, y) for x, y in zip(a, b))
    lab2 = uf.labels()
    stats.append({'stage': 'EIN and ZIP', 'candidate_edges': len(a), 'links_added': n,
                  'conflicts': uf.n_conflict - c0, 'sites': len(np.unique(lab2))})
    print(stats[-1], flush=True)

    # Stage 3. Street address and ZIP code.
    ok = (d['house_no'] != '') & (d['zip5'] != '') & ~d['addr_norm'].str.contains(r'\b(?:PO|P O) BOX\b|^BOX\b')
    d['addr_zip'] = np.where(ok, d['addr_norm'] + '|' + d['zip5'], '')
    a, b = chain_edges(d, 'addr_zip')
    g = guard(d, a, b)
    n_guard3 = int((~g).sum())
    a, b = a[g], b[g]
    c0 = uf.n_conflict
    n = sum(uf.union(x, y) for x, y in zip(a, b))
    lab3 = uf.labels()
    stats.append({'stage': 'address and ZIP', 'candidate_edges': len(a) + n_guard3, 'links_added': n,
                  'conflicts': uf.n_conflict - c0, 'refused_by_industry_guard': n_guard3,
                  'sites': len(np.unique(lab3))})
    print(stats[-1], flush=True)

    # Stage 4. Fuzzy name and address, same house number, blocked on ZIP and on state and city.
    p = pd.concat([fuzzy_pairs(d, ['zip5']), fuzzy_pairs(d, ['state', 'city'])]).drop_duplicates()
    p = p[lab3[p['ix_a'].values] != lab3[p['ix_b'].values]]
    ma = uf.mask[[uf.find(i) for i in p['ix_a'].values]]
    mb = uf.mask[[uf.find(i) for i in p['ix_b'].values]]
    p = p[(ma & mb) == 0]
    A, B = d.iloc[p['ix_a'].values], d.iloc[p['ix_b'].values]
    p['addr_sim'] = [fuzz.token_set_ratio(x, y) for x, y in zip(A['addr_norm'].values, B['addr_norm'].values)]
    p = p[p['addr_sim'] >= 85]
    A, B = d.iloc[p['ix_a'].values], d.iloc[p['ix_b'].values]
    # Establishment names must agree. Company names count only when an establishment name is empty, so
    # that two establishments of one company at one address stay apart.
    p['name_sim'] = [max(fuzz.token_set_ratio(w, x), fuzz.token_set_ratio(w, z), fuzz.token_set_ratio(y, x),
                         fuzz.token_set_ratio(y, z) if (w == '' or x == '') else 0)
                     for w, x, y, z in zip(A['name_norm'].values, B['name_norm'].values,
                                           A['company_norm'].values, B['company_norm'].values)]
    k = industry_class(d)
    same_class = k[p['ix_a'].values] == k[p['ix_b'].values]
    n_before = len(p)
    p = p[same_class & (p['name_sim'].values >= 80)]
    n_guard4 = n_before - len(p)
    p['gap'] = np.abs(years[p['ix_a'].values] - years[p['ix_b'].values])
    p['score'] = p['addr_sim'] + p['name_sim']
    p = p.sort_values(['score', 'gap'], ascending=[False, True])
    c0 = uf.n_conflict
    n = sum(uf.union(x, y) for x, y in zip(p['ix_a'].values, p['ix_b'].values))
    lab4 = uf.labels()
    stats.append({'stage': 'fuzzy name and address', 'candidate_edges': len(p), 'links_added': n,
                  'conflicts': uf.n_conflict - c0, 'refused_by_name_or_industry_rule': n_guard4,
                  'sites': len(np.unique(lab4))})
    print(stats[-1], flush=True)

    out = pd.DataFrame({'row_key': d['row_key'], 'site_s1': lab1, 'site_s2': lab2, 'site_s3': lab3,
                        'site_id': lab4})
    # Check that no site holds two rows in one year.
    assert not out.assign(y=years).duplicated(['site_id', 'y']).any()
    out.to_parquet(OUT / 'site_links.parquet', index=False)
    pd.DataFrame(stats).to_csv(LOG / 'link_stage_counts.csv', index=False)


if __name__ == '__main__':
    main()
