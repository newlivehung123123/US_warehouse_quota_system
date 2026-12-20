"""Check every downloaded file against the size the server reported on 2026-12-19."""
import os, sys
ROOT = sys.argv[1]
EXPECT = {
    'ita_summary/ITA_Data_CY_2016.zip': 12106381,
    'ita_summary/ITA_Data_CY_2017.zip': 14682864,
    'ita_summary/ITA_Data_CY_2018.zip': 16970794,
    'ita_summary/ITA_Data_CY_2019.zip': 18898257,
    'ita_summary/ITA-Data-CY-2020.zip': 19480392,
    'ita_summary/ITA-data-cy2021.zip': 19431073,
    'ita_summary/ITA-data-cy2022.zip': 19730409,
    'ita_summary/ITA_300A_Summary_Data_2023_through_12-31-2024.zip': 24143043,
    'ita_summary/ITA_300A_Summary_Data_2024_through_12-31-2025.zip': 23855931,
    'ita_summary/ITA_300A_Summary_Data_2025_through_08-31-2026.csv': 88383913,
    'ita_case/ITA_Case_Detail_Data_2023_through_12-31-2023OIICS.zip': 130062179,
    'ita_case/ITA_Case_Detail_Data_2024_through_12-31-2025.zip': 86006704,
    'ita_case/ITA_Case_Detail_Data_2025_through_08-31-2026.csv': 474792926,
    'docs/ITA_Data_Dictionary.pdf': 122831,
    'docs/summary_data_dictionary.pdf': 127028,
    'docs/case_detail_data_dictionary.pdf': 190846,
    'docs/case_detail_data_dictionary_2026.pdf': 242622,
    'docs/ITA_data_users_guide.pdf': 336895,
    'severe_injury/January2015toDecember2025.zip': 16356340,
}
bad = 0
for rel, n in EXPECT.items():
    p = os.path.join(ROOT, rel)
    got = os.path.getsize(p) if os.path.exists(p) else None
    ok = got == n
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {rel} expected {n:,} got {got if got is None else f'{got:,}'}")
p = os.path.join(ROOT, 'docs/ComparisonBetweenOSHAITA_Data_and_BLS_SOII_Estimates.pdf')
print('optional comparison PDF', os.path.getsize(p) if os.path.exists(p) else 'missing')
print('mismatches', bad)
