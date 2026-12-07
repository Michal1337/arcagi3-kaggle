#!/usr/bin/env bash
# go_three.sh: e2e_three.sh round a, then round b (cards swapped), then both reports
J=~/arc3/fi071/jobs
$J/e2e_three.sh a
$J/kill_qwen_all.sh > /dev/null 2>&1; sleep 10
$J/e2e_three.sh b
$J/kill_qwen_all.sh > /dev/null 2>&1
$J/e2e_three_report.sh a > $J/e2e_three_report_a.txt 2>&1
$J/e2e_three_report.sh b > $J/e2e_three_report_b.txt 2>&1
echo "go_three done $(date +%T)"
