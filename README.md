**State Warehouse Quota Laws, Algorithmic Management and Injury Rates in United States Warehouses**

Code, results and data records for the paper “State Warehouse Quota Laws, Algorithmic Management and Injury Rates in United States Warehouses”, now under review.

California, New York, Minnesota, Washington and Oregon put warehouse quota laws in force between 2022 and 2025. The study compares injury rates at warehouse sites covered by the five state quota laws with injury rates at similar sites in states without a quota law, in a stacked difference-in-differences design estimated by Poisson pseudo-maximum likelihood. The site records come from the Injury Tracking Application (ITA) of the Occupational Safety and Health Administration (OSHA), where employers file the annual summary of work injuries (OSHA Form 300A), for 2016 to 2025, and from the ITA case records for 2023 to 2025. Injury rates from the Survey of Occupational Injuries and Illnesses (SOII) of the Bureau of Labor Statistics (BLS), OSHA inspection records and OSHA Severe Injury Reports complete the data.

**Contents of the repository**

- `code/` holds the scripts, numbered in the order they run, and two shared modules, `ppml_panel.py` (the Poisson pseudo-maximum likelihood estimator for stacked panels) and `specs.py` (the law dates and the regression specifications).
- `output/exhibits/` holds Figures 1 and 2 of the paper and Figures S1 to S5 of the supplementary materials as PDF and PNG files. `output/exhibits/tables/` holds the 39 tables as CSV files, and `index.csv` in that folder gives the title of each table.
- `output/estimates/`, `output/inference/`, `output/robustness/`, `output/bunching/` and `output/composition/` hold the estimates behind the tables. `output/inference/ri_draws/` holds the 9,999 randomisation inference draws, and `output/robustness/site_trend_ri_draws/` holds the randomisation draws for the check with a linear trend for every site.
- `output/tables/` holds the sample counts and data checks, and `output/logs/` holds the run logs.
- `data_raw/download_log.tsv` gives the address, size in bytes and SHA-256 checksum of every OSHA file downloaded on 19 December 2026.
- `data_raw/bls_soii/` holds the BLS SOII injury rates that the scripts use, and `README.txt` in that folder records how the rates were extracted.
- `data_raw/osha_enforcement/` holds the OSHA inspection records in the study industries from 2016 onwards, streamed from data.dol.gov on 19 December 2026 by `code/02_stream_inspections.py`. OSHA adds new inspections to the source files, so the extract used for the paper is kept here, and running `02_stream_inspections.py` again replaces the extract with the current records.

**Data not in the repository**

The downloaded OSHA files (990 MB) and the files that the scripts build from them in `data/` (337 MB) are not in the repository, because several of the files exceed the GitHub limit of 100 MB per file. The OSHA files are public, and `code/01_download_osha.sh` downloads every file from the addresses in `data_raw/download_log.tsv`. OSHA can reissue the files for recent years, so a later download may differ from the files used for the paper. `code/03_verify_downloads.py` compares every downloaded file with the size recorded on 19 December 2026, and the SHA-256 checksums in `data_raw/download_log.tsv` identify the exact files. The OSHA and BLS data are works of the United States government and carry no copyright in the United States.

**Software**

The scripts were run with Python 3.13.5 on macOS, with the package versions in `requirements.txt`. `code/01_download_osha.sh` is a zsh script and uses the macOS `stat` command. Every script finds the repository folders from the location of the script, so the scripts run from any working folder. The randomisation draws and the bootstrap draws use fixed seeds, and `output/inference/ri_assignments.csv` records every random assignment of the laws to comparison states.

**Order of the scripts**

Run the scripts in the order below. Script 20 writes the file that script 19 needs for Table S29, so script 20 runs before script 19.

```bash
pip install -r requirements.txt
zsh code/01_download_osha.sh
python3 -I code/02_stream_inspections.py
python3 -I code/03_verify_downloads.py data_raw
unzip data_raw/severe_injury/January2015toDecember2025.zip -d data_raw/severe_injury/extracted
python3 -I code/04_parse_ita.py
python3 -I code/05_link_sites.py
python3 -I code/06_build_stacks.py
python3 -I code/07_check_panel.py
python3 -I code/08_build_triggers.py
python3 -I code/09_parse_cases.py
python3 -I code/10_inspections.py
python3 -I code/11_sir_coverage.py
python3 -I code/12_prepare_analysis.py
python3 -I code/13_validate_ppml.py
python3 -I code/14_main_estimates.py
python3 -I code/15_bunching.py
python3 -I code/16_inference.py placebo
python3 -I code/16_inference.py ri
python3 -I code/16_inference.py wild
python3 -I code/16_inference.py summary
python3 -I code/17_composition.py means
python3 -I code/17_composition.py logs
python3 -I code/18_robustness.py checks
python3 -I code/18_robustness.py rc
python3 -I code/18_robustness.py alt
python3 -I code/18_robustness.py types
python3 -I code/20_site_trends.py estimates
python3 -I code/20_site_trends.py ri 999
python3 -I code/20_site_trends.py summary 999
python3 -I code/19_tables_figures.py figures
python3 -I code/19_tables_figures.py tables
```

With eight worker processes on an Apple M2 computer, the 9,999 draws of `16_inference.py ri` took about 35 minutes and the draws of `20_site_trends.py ri` took about 90 minutes.

**Licence**

The code is released under the MIT License in `LICENSE`.
