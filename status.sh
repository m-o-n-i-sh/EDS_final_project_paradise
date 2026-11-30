#!/bin/bash
# One-glance progress of the data collection and training jobs.  Usage: bash status.sh
cd "$(dirname "$0")"
obs=$(($(wc -l < data/inat/observations.csv) - 1))
echo "== $(date '+%Y-%m-%d %H:%M')"
echo "photos   : $(ls data/inat/images 2>/dev/null | wc -l) downloaded (target ~16,600)  $(pgrep -f download_images.py >/dev/null && echo '[running]' || echo '[stopped]')"
echo "weather  : $(ls data/inat/weather 2>/dev/null | wc -l) / ${obs} observations  $(pgrep -f fetch_weather.py >/dev/null && echo '[running]' || echo '[stopped]')"
grep "rate limited" logs/fetch_weather.log 2>/dev/null | tail -1 | sed 's/^/           last limit: /'
echo "slurm    :"; squeue -u "$USER" -o "  %.10i %.20j %.2t %.10M %R" 2>/dev/null | tail -n +1
