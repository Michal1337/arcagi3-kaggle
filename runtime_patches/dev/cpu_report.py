"""cpu_report.py CPUMON_LOG: summary of a cpumon.sh log - the run queue (runnable threads vs 128 hardware threads),
how many CPUs were busy, and the threads that used the most CPU, grouped by command (vLLM engine / workers / API
servers, the harness, sandboxes): mean and max %CPU and how many samples a thread spent above 90 %."""
import collections
import statistics
import sys

runq, busy_cpus, cs = [], [], []
threads = collections.defaultdict(list)  # (tgid, tid, command) -> [%CPU per sample]
pid_col = tid_col = cpu_col = cmd_col = None
for line in open(sys.argv[1]):
    parts = line.split()
    if not parts:
        continue
    if parts[0] == "vmstat" and len(parts) > 12:
        runq.append(int(parts[1]))
        cs.append(int(parts[12]))
    elif parts[0] == "mpstat":
        vals = [float(p.split(":")[1]) for p in parts[1:] if ":" in p]
        if vals:
            busy_cpus.append(sum(v > 50 for v in vals))
    elif parts[0] == "thread":
        f = parts[1:]
        # pidstat -h -t: Time UID TGID TID %usr %system %guest %wait %CPU CPU Command
        try:
            tgid, tid, pcpu, cmd = f[2], f[3], float(f[8]), " ".join(f[10:])
        except (IndexError, ValueError):
            continue
        threads[(tgid, tid, cmd)].append(pcpu)
n = len(runq)
print(f"{n} samples; runnable threads: mean {statistics.mean(runq):.1f}, p90 {sorted(runq)[int(0.9 * n)] if n else 0}, "
      f"max {max(runq) if n else 0} (128 hardware threads); context switches/s mean {statistics.mean(cs) if cs else 0:.0f}")
if busy_cpus:
    print(f"CPUs > 50 % busy: mean {statistics.mean(busy_cpus):.1f}, max {max(busy_cpus)}")
groups = collections.defaultdict(lambda: [0.0, 0, 0, 0.0])  # command -> [cpu sum, thread-samples, >90 samples, max]
for (tgid, tid, cmd), vals in threads.items():
    key = cmd.split()[0] if tid == "-" else "  " + cmd.split()[0]
    g = groups[key]
    g[0] += sum(vals)
    g[1] += len(vals)
    g[2] += sum(v > 90 for v in vals)
    g[3] = max(g[3], max(vals))
print(f"{'command (indented = thread)':34s} {'cores used (mean)':>17s} {'max %':>6s} {'samples > 90 %':>15s}")
for cmd, (s, k, hot, mx) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:25]:
    print(f"{cmd[:34]:34s} {s / max(n, 1) / 100:17.2f} {mx:6.0f} {hot:15d}")
