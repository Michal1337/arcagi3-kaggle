#!/usr/bin/env bash
# e2e_three_report.sh a|b: per server (N / P / Q = P / S = PS): gen tok/s, the next turns not resumed at the reply end
# and the far-back ones by cause (trace_report.py), the re-tokenized replies by kind (retok_classes.py), the far-back
# resumes seen from the harness (evict_detail.py)
J=~/arc3/fi071/jobs; L=~/arc3/fi071/logs; T=~/arc3/fi071/tools; R=${1:?a or b}
grep -h "gen_tps\|DONE\|FAILED" $J/e2e_t${R}*.status | cut -c1-140
for f in $(ls $L/vllm_t${R}?_g?.log); do
  python3 $T/trace_report.py $f | grep -E "^==|^ +[0-9]+ "
  RT=$HOME/arc3/lord_runtime_audit GPU= ~/arc3/rt_env_job.sh python3 $T/retok_classes.py $f 2>&1 | grep -E "^ +[0-9]+ "
done
cd ~/arc3/wt_main && python3 $T/evict_detail.py $(cd runs && ls -d e2e_t${R}?_g?) 2>&1 | grep "far-back"
