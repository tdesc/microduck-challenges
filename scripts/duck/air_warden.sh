#!/bin/bash
# Duck Air Warden — резидентный исполнитель на Air (launchd, KeepAlive).
# Читает ордера (air_orders.json), держит школу живой (auto-resume от последнего
# чекпойнта), пишет heartbeat для фабрики на Pro. Не спит сам — launchd охраняет.
export PATH="/Users/tdesc/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
REPO="/Users/tdesc/microduck-challenges"
ORDERS="$REPO/duck_receipts/air_orders.json"
HB="$REPO/duck_receipts/air_heartbeat.json"
cd "$REPO" || exit 1

parse() { python3 -c "
import json
try: d = json.load(open('$ORDERS'))
except Exception: d = {}
import sys
print(d.get('$1', '$2'))" 2>/dev/null; }

while true; do
  TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  POWER=$(pmset -g batt | head -1)
  AC="no"; echo "$POWER" | grep -q "AC Power" && AC="yes"
  MISSION=$(parse mission idle)
  RUN=$(parse run_name idle)
  TASK=$(parse task Mjlab-GotATalent-MicroDuck)
  NENV=$(parse num_envs 256)
  MAXIT=$(parse max_iterations 600)
  SEED=$(parse seed 3)

  TRAINER=$(ps aux | grep "run-name $RUN" | grep -v grep | wc -l | tr -d ' ')
  ACTION="idle"
  if [ "$MISSION" != "idle" ] && [ "$TRAINER" -eq 0 ]; then
    if [ "$AC" = "yes" ]; then
      RUN_DIR=$(find "$REPO/logs/rsl_rl" -maxdepth 2 -name "*_$RUN" -type d 2>/dev/null | head -1)
      RESUME=""
      if [ -n "$RUN_DIR" ]; then
        LAST=$(ls "$RUN_DIR"/model_*.pt 2>/dev/null | sed -E 's/.*model_([0-9]+)\.pt/\1/' | sort -n | tail -1)
        if [ -n "$LAST" ] && [ "$LAST" != "0" ]; then
          RESUME="--agent.resume True --agent.load_run $(basename "$RUN_DIR") --agent.load_checkpoint model_$LAST.pt"
          ACTION="resume_from_$LAST"
        else
          ACTION="fresh_start"
        fi
      else
        ACTION="fresh_start"
      fi
      EXTRA=$(parse env_extra "")
      nohup caffeinate -dis env MICRODUCK_WARM_START=1 $EXTRA uv run train "$TASK" \
        --gpu-ids None --env.scene.num-envs "$NENV" --agent.max-iterations "$MAXIT" \
        --agent.seed "$SEED" --agent.save-interval 25 --agent.logger tensorboard \
        --agent.run-name "$RUN" $RESUME > "/tmp/$RUN.log" 2>&1 &
      ACTION="$ACTION (pid $!)"
      sleep 30
    else
      ACTION="on_battery_hold"
    fi
  elif [ "$TRAINER" -gt 0 ]; then
    ACTION="running"
  fi

  LASTIT=$(grep -E "Learning iteration" "/tmp/$RUN.log" 2>/dev/null | tail -1 | grep -oE "[0-9]+/[0-9]+")
  REWRD=$(grep -E "Mean reward" "/tmp/$RUN.log" 2>/dev/null | awk '{print $NF}' | tail -1)
  TRAINER=$(ps aux | grep "run-name $RUN" | grep -v grep | wc -l | tr -d ' ')
  python3 - "$TS" "$AC" "$MISSION" "$RUN" "$TRAINER" "$ACTION" "$LASTIT" "$REWRD" <<'PY'
import json, sys
ts, ac, mission, run, trainer, action, lastit, reward = sys.argv[1:9]
hb = {"schema": "colony.glass.air_heartbeat.v1", "ts": ts, "machine": "air",
      "power": "AC" if ac == "yes" else "battery", "mission": mission, "run": run,
      "trainer_alive": trainer != "0", "action": action, "last_iter": lastit, "reward": reward}
open("/Users/tdesc/microduck-challenges/duck_receipts/air_heartbeat.json", "w").write(json.dumps(hb, ensure_ascii=False))
PY
  sleep 120
done
