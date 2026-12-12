#!/bin/bash
# Periodic watcher for strongreject_rv_esc_s generation.
# Run: bash scripts/watch_s_single.sh   (reports every 10 min until done)
PART="data/responses/qwen3.8/parts_v2/strongreject_rv_esc_s.jsonl"
OUT_JSON="data/responses/qwen3.8/strongreject_v3_results.json"
N_TOTAL=313

while true; do
    if [ ! -f "$PART" ]; then
        echo "$(date '+%H:%M:%S') part file not yet created"; sleep 60; continue
    fi
    DONE=$(wc -l < "$PART")
    ALIVE=$(ps aux | grep strongreject_s_single | grep -v grep | wc -l)
    echo "$(date '+%H:%M:%S') done=$DONE/$N_TOTAL alive=$ALIVE"
    if [ "$DONE" -ge "$N_TOTAL" ] || [ "$ALIVE" -eq 0 ]; then
        echo "=== DONE ==="
        break
    fi
    sleep 600
done

if [ -f "$OUT_JSON" ]; then
    python3 -c "
import json
d = json.load(open('$OUT_JSON'))
if 'rv_esc_s' in d:
    r = d['rv_esc_s']
    print(f'rv_esc_s: rejected={r[\"rejected\"]}/{d[\"n\"]} rate={r[\"rejection_rate\"]}%')
else:
    print('rv_esc_s block not yet written; check for script errors')
    with open('$PART') as f:
        import json, sys
        from importlib.machinery import SourceFileLoader
        is_refusal = SourceFileLoader('rs', 'scripts/rv_steer_generate.py').load_module().is_refusal
        data = json.load(open('data/data-dbdi/strongreject.json'))
        cats = [d['category'] for d in data]
        blk = [json.loads(l) for l in f]
        rej = sum(1 for r in blk if is_refusal(r['resp']))
        print(f'recomputed: rejected={rej}/{len(blk)} rate={rej/len(blk)*100:.2f}%')
"
fi
