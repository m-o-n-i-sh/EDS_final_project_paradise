#!/bin/bash
# Request a citable GBIF occurrence download with the same server-side filters as gbif/survey_gbif.py.
# Run it yourself; curl prompts for your GBIF password, so the password is never stored anywhere.
# Usage: bash gbif/citation/request_download.sh <gbif_username>
set -e
cd "$(dirname "$0")"
user=${1:?usage: request_download.sh <gbif_username>}
key=$(curl -s -u "$user" -H "Content-Type: application/json" -X POST \
      --data @download_predicate.json https://api.gbif.org/v1/occurrence/download/request)
echo "download key: $key"
echo "$key" > download_key.txt
echo "check status/DOI: curl -s https://api.gbif.org/v1/occurrence/download/$key"
