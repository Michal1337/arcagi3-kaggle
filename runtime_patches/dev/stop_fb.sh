#!/usr/bin/env bash
# stop_fb.sh: stop a running e2e_fb.sh (its e2e_ab.sh wrappers, harness agents, the 4 servers)
pkill -f "jobs/e2e_fb.sh" 2>/dev/null
pkill -f "jobs/e2e_ab.sh fb" 2>/dev/null
pkill -f "scripts/run_agent.py --llm-url http://127.0.0.1:1812" 2>/dev/null
bash ~/arc3/fi071/jobs/kill_qwen_all.sh
