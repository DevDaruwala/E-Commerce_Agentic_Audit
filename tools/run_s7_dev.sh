#!/usr/bin/env bash
# S7 dev run, overnight driver. Resumable: if it stops, run the same command again (done alerts are skipped).
#   nohup systemd-inhibit --what=sleep:idle --who=s7dev --why="S7 dev run" bash tools/run_s7_dev.sh > reports/s7_runs/s7dev_driver.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
R=reports/s7_runs

echo "$(date) start"
python tools/run_s7_dev.py --system vote     > $R/s7dev_vote_console.log 2>&1
python tools/run_s7_dev.py --system voterank > $R/s7dev_voterank_console.log 2>&1
echo "$(date) vote and vote-rank done"

python tools/run_s7_dev.py --system qwen2.5 > $R/s7dev_qwen25_console.log 2>&1
ollama stop qwen2.5:7b >> $R/s7dev_qwen25_console.log 2>&1
echo "$(date) qwen2.5 done"

python tools/run_s7_dev.py --system qwen3 > $R/s7dev_qwen3_console.log 2>&1
ollama stop qwen3:8b >> $R/s7dev_qwen3_console.log 2>&1
echo "$(date) qwen3 done"

touch $R/s7dev_FINISHED
