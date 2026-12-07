#!/usr/bin/env bash
# stop_pp.sh: stop the pipeline-parallel tests (pp_probe.sh / pp_ab.sh wrappers, their probes, the server on 18125)
for pat in "jobs/pp_probe.sh" "jobs/pp_ab.sh" "probe_dist.py 18125" "probe_dc_uniq.py 18125" "probe_pin.py 18125"; do
  pkill -f "$pat" 2>/dev/null
done
~/arc3/fi071/jobs/kill_port.sh 18125
echo "left: $(pgrep -fc "jobs/pp_probe.sh|jobs/pp_ab.sh|py 18125")"
