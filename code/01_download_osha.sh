#!/bin/zsh
# Download OSHA ITA files, data dictionaries and Severe Injury Reports into data_raw/.
# Run on 2026-12-19. Each source goes in its own folder. Logs size and SHA-256.
set -e
UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
ROOT="${0:A:h:h}/data_raw"
B=https://www.osha.gov/sites/default
get () { mkdir -p "$ROOT/$1"; out="$ROOT/$1/$(basename "$2" | sed 's/%20/_/g')";
  curl -sSf -A "$UA" --retry 3 --connect-timeout 30 --speed-limit 1000 --speed-time 120 -o "$out" "$B/$2";
  echo "$(date -u +%FT%TZ)\t$B/$2\t$(stat -f %z "$out")\t$(shasum -a 256 "$out" | cut -d' ' -f1)" >> "$ROOT/download_log.tsv";
  echo "done $out"; }
for f in "files/ITA%20Data%20CY%202016.zip" "files/ITA%20Data%20CY%202017.zip" "files/ITA%20Data%20CY%202018.zip" \
         "files/ITA%20Data%20CY%202019.zip" files/ITA-Data-CY-2020.zip files/ITA-data-cy2021.zip files/ITA-data-cy2022.zip \
         files/ITA_300A_Summary_Data_2023_through_12-31-2024.zip files/ITA_300A_Summary_Data_2024_through_12-31-2025.zip \
         largefiles/ITA_300A_Summary_Data_2025_through_08-31-2026.csv; do get ita_summary "$f"; done
for f in largefiles/ITA_Case_Detail_Data_2023_through_12-31-2023OIICS.zip files/ITA_Case_Detail_Data_2024_through_12-31-2025.zip \
         largefiles/ITA_Case_Detail_Data_2025_through_08-31-2026.csv; do get ita_case "$f"; done
for f in files/ITA_Data_Dictionary.pdf files/summary_data_dictionary.pdf files/case_detail_data_dictionary.pdf \
         files/case_detail_data_dictionary_2026.pdf files/ITA_data_users_guide.pdf; do get docs "$f"; done
get severe_injury files/January2015toDecember2025.zip
# The HEAD request for this PDF hung on 2026-12-19, so a failure here is reported and does not stop the run.
get docs files/ComparisonBetweenOSHAITA_Data_and_BLS_SOII_Estimates.pdf || echo "FAILED ComparisonBetweenOSHAITA_Data_and_BLS_SOII_Estimates.pdf"
echo ALL_DONE
