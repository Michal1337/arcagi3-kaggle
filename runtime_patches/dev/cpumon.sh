#!/usr/bin/env bash
# cpumon.sh OUT SECONDS: the CPU picture of a run, one sample every ~10 s into OUT: run queue / context switches /
# us sy id (vmstat), every CPU's busy % (mpstat), and every thread above 5 % CPU (pidstat -t, 2 s window, with its
# process's command line head) - for cpu_report.py
OUT=$1
END=$(( $(date +%s) + ${2:-1200} ))
while [ "$(date +%s)" -lt "$END" ]; do
  {
    echo "## $(date +%s)"
    echo "vmstat $(vmstat 1 2 | tail -1)"
    echo "mpstat $(mpstat -P ALL 1 1 | awk '/^Average/ && $2 ~ /^[0-9]+$/ {printf "%s:%.0f ", $2, 100 - $NF}')"
    pidstat -t -u -h 2 1 | awk 'NR > 2 && /^#/ {for (i = 1; i <= NF; i++) if ($i == "%CPU") c = i - 1; next}
                                 c && $c + 0 > 5 {print "thread", $0}'
  } >> "$OUT" 2>/dev/null
  sleep 6
done
