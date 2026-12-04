#!/usr/bin/env bash
# Log GPU hotspot temperatures once a minute. If one reaches 92 C, stop the generation stress (81), not the
# SkyRL run: on 2026-11-16 the platform removed a pod when a GPU reached 97 C.
#   nohup bash 82_tempwatch.sh > /dev/null 2>&1 < /dev/null &
E1_ROOT="${E1_ROOT:-/root/skyrl-amd-e1}"
mkdir -p "$E1_ROOT/logs"
while true; do
    line="$(amd-smi metric -t --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /^[0-9]+$/ {printf "%s:%s ", $1, $3; if ($3 + 0 > m) m = $3 + 0} END {printf "max=%d", m}')"
    echo "$(date -u +%H:%M:%S) $line" >> "$E1_ROOT/logs/temps.log"
    m="${line##*max=}"
    if [ "${m:-0}" -ge 92 ] && pgrep -f "[8]1_sleep_stress" > /dev/null; then
        pkill -f "[8]1_sleep_stress"
        echo "$(date -u +%H:%M:%S) tempwatch: hotspot ${m} C, stopped the generation stress" >> "$E1_ROOT/logs/chain.status"
    fi
    sleep 60
done
