#!/usr/bin/env python3
"""Duck Glass Factory: стеклянный поток + Mission Control распределённых дуг.

Собирает состояние обеих машин (Pro локально, Air через Warden-heartbeat),
издаёт glass-события (colony.glass.duck_event.v1) в duck_glass.jsonl и
перегенерирует Mission Control (mission_control.html). Роли по контракту
glass_factory_team_v1: zcode=координатор, машины=исполнители, судьи=оценщики,
спонсор=власть. Один вызов = один цикл; луп 5 мин на хосте.

Usage: duck_glass_factory.py
"""
import json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/Users/valentin.kalinin/workspace/external/microduck-challenges")
GLASS = REPO / "duck_receipts" / "duck_glass.jsonl"
MISSION = REPO / "duck_receipts" / "mission_control.html"
AIR = "valentin@192.168.0.80"
AIR_HOME = "/Users/tdesc"

WORK_ORDERS = [
    {"id": "WO-1", "arc": "talent_actor2 (анти-ленивая школа)", "machine": "air", "gate": "СЦЕНА1 seated >= 50%", "status": "REFUTED закрыт"},
    {"id": "WO-2", "arc": "talent_load1 (DR-пассажир 0.15-0.35 кг)", "machine": "pro", "gate": "СЦЕНА1 seated >= 50% к 400", "status": "REFUTED закрыт (пик 7%, позитив-контроль)"},
    {"id": "WO-3", "arc": "пьедестал полный (залез+подъём+прыжок)", "machine": "—", "gate": "требует сданного actor3 + mount-курикулум", "status": "BLOCKED честно"},
    {"id": "WO-4", "arc": "хор стоя «Ария и поклон»", "machine": "pro", "gate": "все сцены PASS у quack-sonata", "status": "ГОТОВ К ПОСТАНОВКЕ"},
    {"id": "WO-5", "arc": "talent_actor3 (ФИКС наблюдаемости: obs несёт alpha)", "machine": "air", "gate": "экзамен seated >= 50%", "status": "СДАН: 98% (9.7/9.9s) — ПЕРВЫЙ КОМАНДНЫЙ АКТЁР CPU!"},
    {"id": "WO-6", "arc": "mount_cur1 (бокс-куррикулум: подход+залезание)", "machine": "pro", "gate": "подход >=80% времени, на боксе >=40% к 500", "status": "в работе (375+/800)"},
    {"id": "WO-7", "arc": "roller_air2 (роллеры-марафон 1500)", "machine": "air", "gate": "5/5 финишей < 33.6s", "status": "погиб на 37 при ребуте — резюм взведён после mount_cur2"},
    {"id": "WO-8", "arc": "mount_cur2_air (перч seed 5, MICRODUCK_MOUNT=1)", "machine": "air", "gate": "как mount_cur1", "status": "ЗАВЕРШЕНА 800/800 — удвоение данных перч-адаптации"},
]

def sh(cmd, timeout=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:
        return f"ERR {e}"

def collect_pro():
    out = {}
    out["load1_iter"] = sh("grep -E 'Learning iteration' /tmp/talent_load1.log 2>/dev/null | tail -1 | grep -oE '[0-9]+/[0-9]+'").strip()
    out["load1_reward"] = sh("grep -E 'Mean reward' /tmp/talent_load1.log 2>/dev/null | awk '{print $NF}' | tail -1").strip()
    out["chain_head"] = sh("/Users/valentin.kalinin/.pyenv/versions/3.11.11/bin/python3 scripts/duck/outcome_receipt.py verify 2>/dev/null | tail -1").strip()
    out["load"] = sh("uptime").strip()[-34:]
    return out

def collect_air():
    # Air Warden (launchd) пишет heartbeat — фабрика читает ЕГО, не сырые логи
    s = sh(f"ssh -o BatchMode=yes -o ConnectTimeout=8 {AIR} 'cat {AIR_HOME}/microduck-challenges/duck_receipts/air_heartbeat.json 2>/dev/null'", timeout=45)
    try:
        hb = json.loads(s.strip())
        return {"air_heartbeat": hb, "air_online": True}
    except Exception:
        return {"air_heartbeat": None, "air_online": False}

def events(state):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ev = []
    ev.append({"schema": "colony.glass.duck_event.v1", "ts": ts, "machine": "pro",
               "kind": "training", "run": "talent_load1",
               "note": f"iter={state.get('load1_iter','?')} reward={state.get('load1_reward','?')} (REFUTED задокументирован)"})
    hb = state.get("air_heartbeat")
    if hb:
        ev.append({"schema": "colony.glass.duck_event.v1", "ts": ts, "machine": "air",
                   "kind": "warden_heartbeat", "run": str(hb.get("run", "")),
                   "note": f"mission={hb.get('mission')} trainer={'жив' if hb.get('trainer_alive') else 'нет'} action={hb.get('action')} iter={hb.get('last_iter')} reward={hb.get('reward')} power={hb.get('power')}"})
    else:
        ev.append({"schema": "colony.glass.duck_event.v1", "ts": ts, "machine": "air",
                   "kind": "air_offline", "run": "", "note": "Air недоступен (заявлено явно — закон 7)"})
    ev.append({"schema": "colony.glass.duck_event.v1", "ts": ts, "machine": "pro",
               "kind": "receipt_chain", "note": state.get("chain_head", "")})
    for wo in WORK_ORDERS:
        ev.append({"schema": "colony.glass.duck_event.v1", "ts": ts, "machine": wo["machine"],
                   "kind": "work_order", "run": wo["id"],
                   "note": f"{wo['arc']} | гейт: {wo['gate']} | {wo['status']}"})
    return ev

def mission(state, evs):
    hb = state.get("air_heartbeat")
    if hb:
        air_rows = "".join(
            f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in [
                ("power", hb.get("power")), ("миссия", f"{hb.get('mission')} ({hb.get('run')})"),
                ("действие стража", hb.get("action")), ("тренер", "жив" if hb.get("trainer_alive") else "нет"),
                ("итерация", hb.get("last_iter")), ("reward", hb.get("reward"))])
    else:
        air_rows = "<tr><td colspan=2>Air offline (заявлено явно — закон 7)</td></tr>"
    ev_rows = "".join(
        f"<tr><td>{e['machine']}</td><td>{e['kind']}</td><td>{e.get('run','')}</td><td>{e['note'][:160]}</td></tr>"
        for e in evs)
    wo_rows = "".join(
        f"<tr><td>{w['id']}</td><td>{w['machine']}</td><td>{w['arc']}</td><td>{w['gate']}</td><td>{w['status']}</td></tr>"
        for w in WORK_ORDERS)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Duck Mission Control</title>
<style>body{{background:#101218;color:#e8ebf0;font-family:Menlo,monospace;margin:24px}}
h1{{color:#ffd054}} h2{{color:#64a0ff}} table{{border-collapse:collapse;width:100%}}
td{{border:1px solid #2c303c;padding:6px 10px}} .ok{{color:#7ee787}} .warn{{color:#ffa657}}</style></head><body>
<h1>🦆 DUCK MISSION CONTROL — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</h1>
<h2>Колония: паспорт microduck-glass в реестре (PR #137) · Протокол DUCK_CORTEX_SLOT v2 · Warden на Air</h2>
<h2>🛡️ AIR — резидентный исполнитель (valentin@192.168.0.80, Warden launchd)</h2>
<table>{air_rows}</table>
<h2>💻 PRO — координатор</h2>
<p>talent_load1: iter={state.get('load1_iter','?')} reward={state.get('load1_reward','?')} · {state.get('load','')}</p>
<h2>🏭 НАД ЧЕМ РАБОТАЕМ (ордера завода)</h2>
<table><tr><th>ордер</th><th>машина</th><th>дуга</th><th>гейт</th><th>статус</th></tr>{wo_rows}</table>
<h2>📡 СТЕКЛЯННЫЙ ПОТОК (текущий цикл)</h2>
<table><tr><th>машина</th><th>тип</th><th>забег</th><th>заметка</th></tr>{ev_rows}</table>
<h2>📜 ЦЕПЬ КВИТАНЦИЙ</h2><p class="ok">{state.get('chain_head','')}</p>
</body></html>"""

def cycle():
    state = {**collect_pro(), **collect_air()}
    evs = events(state)
    with open(GLASS, "a") as fh:
        for e in evs:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    MISSION.write_text(mission(state, evs))
    print(f"[{datetime.now().strftime('%H:%M:%S')}] glass+{len(evs)} events, mission control обновлён")

if __name__ == "__main__":
    cycle()
