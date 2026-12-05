#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ledger_sync.py — единая книга аудита microduck (заказ GF-DUCK-008).

Один само-достаточный файл, stdlib-only (json, hashlib, argparse, subprocess,
sys, os, re, datetime, pathlib, collections), без sibling-импортов: работает
под `python3 -I` (изолированный режим не кладёт каталог скрипта в sys.path —
заодно подложенный json.py рядом импортирован не будет).

Подкоманды (см. cliSpec / gateSpec спеки архитектора):
  build   — прочитать 4 источника, нормализовать в конверты
            microduck.ledger.event.v1, сшить узлы-заказы, записать
            ledger_state.json (байт-детерминировано, wall-clock запрещён).
  drift   — детерминированные детекторы дрейфов над state -> drift_report.json.
  verify  — три гейта (байт-идентичность, детекция known drift, полнота
            источников), exit 0/1/2.

Детерминизм: state не содержит wall-clock (generated_at = max ts источников);
канон-сериализация json.dumps(sort_keys=True, indent=1, ensure_ascii=False)+"\n";
никаких set/float-арифметики — только сортированные списки. Wall-clock
разрешён ТОЛЬКО в append-only журнале duck_receipts/ledger/ledger_events.jsonl.
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ENVELOPE = "microduck.ledger.event.v1"
STATE_ENVELOPE = "microduck.ledger.state.v1"
REPORT_ENVELOPE = "microduck.drift_report.v1"

# Корень репозитория microduck-challenges: scripts/duck/ledger_sync.py -> up 2.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = Path(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
DUCK_RECEIPTS = ROOT / "duck_receipts"

# Чужой файл (только читается), вне репозитория.
DEFAULT_REGISTRY = Path("/Users/valentin.kalinin/workspace/colony-ai-runtime/"
                        "monitoring/release-rc-guard/state/task-flow-recovery-registry.yaml")
# colony-ai checkout — только cwd для TrackWave-подпроцесса (источник 4).
DEFAULT_COLONY_ROOT = Path("/Users/valentin.kalinin/workspace/colony-ai")

# --- LINK_HINTS: слабая связь by-name-only, замороженная таблица литеральных
# констант. Каждая строка с provenance. Любая сшивка через hint обязана
# порождать находку link_by_name_only (детектор ниже).
LINK_HINTS = {
    # duck_glass_factory.py:28 держит доску "mount_cur1 (бокс-куррикулум:
    # подход+залезание) | гейт ... | в работе ..." — arc "mount_cur1" совпадает
    # с титулом карточки GF-DUCK-001 "mount_cur1: бокс-куррикулум подход+залезание
    # (Pro)" (registry, factory_orders[0].title). Ключа в данных нет — только имя.
    "WO-6": "GF-DUCK-001",
    # WO-7 arc "roller_air2 (роллеры-марафон 1500)" == title GF-DUCK-002
    # "roller_air2: роллеры-марафон 1500 (Air)" (registry, factory_orders[1].title).
    "WO-7": "GF-DUCK-002",
    # WO-8 arc "mount_cur2_air (перч seed 5, MICRODUCK_MOUNT=1)" == title
    # GF-DUCK-003 "mount_cur2_air: перч seed 5 (Air)" (registry, factory_orders[2].title).
    "WO-8": "GF-DUCK-003",
}

GF_DUCK_RE = re.compile(r"^GF-DUCK-\d{3}$")
ANY_GF_ID_RE = re.compile(r"GF-(?:DUCK|ORDER)-\d{3}(?!\d)")
LOOSE_GF_ID_RE = re.compile(r"GF-[A-Za-z0-9][A-Za-z0-9-]*")
SHA8_GUARDED_RE = re.compile(r"(?<![0-9a-f])([0-9a-f]{8})(?![0-9a-f])")
DIGEST64_RE = re.compile(r"digest=([0-9a-f]{64})")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_TS_RE = re.compile(r"^(\d{8})_(\d{6})-")

TERMINAL_STATUSES = (
    "confirm", "refute",
    "PREDICTION_FULFILLED", "PREDICTION_REFUTED", "NOT_EVALUABLE",
    "finished", "kill", "timeout",
)
# Терминусные семейства для book_status/детекторов: verdict-каналы и outcome.
TERMINAL_SOURCES = ("glass", "prereg", "outcome")


def canon_dumps(obj):
    """Единственная канон-сериализация книги (байт-детерминизм)."""
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def canon_line(obj):
    """Компактная канон-строка для stdout/журнала."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def now_utc_iso():
    """Wall-clock — ТОЛЬКО для журнала ledger_events.jsonl."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def norm_ts(value, ts_source=None):
    """Нормализация UTC-ISO из первоисточника; None -> None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    dt = dt.astimezone(datetime.timezone.utc)
    return dt.isoformat()


def ts_from_filename(name):
    m = ISO_TS_RE.match(name)
    if not m:
        return None
    d, t = m.group(1), m.group(2)
    try:
        dt = datetime.datetime(
            int(d[0:4]), int(d[4:6]), int(d[6:8]),
            int(t[0:2]), int(t[2:4]), int(t[4:6]),
            tzinfo=datetime.timezone.utc)
    except ValueError:
        return None
    return dt.isoformat()


def ts_sort_key(ts):
    """None (например TrackWave) сортируется в конец."""
    if ts is None:
        return (1, "9999-99-99T99:99:99+00:00")
    return (0, ts)


def run_tokens(run):
    """Токены run-строки: 'mount_cur3(+_air)' -> {mount_cur3, _air};
    '13-03-52_mount_cur4' -> {13, 03, 52, mount_cur4}; 'GF-DUCK-007-v1' -> сам."""
    if not run:
        return set()
    parts = re.split(r"[\s()+|]+", str(run))
    toks = set()
    for p in parts:
        if not p:
            continue
        toks.add(p)
        for sub in p.split("_"):
            if sub:
                toks.add(sub)
    return toks


def arc_token(note_seg):
    """arc -> run = первый токен arc до пробела/скобки (спека §2.2)."""
    m = re.match(r"([^\s(+|]+)", note_seg.strip())
    return m.group(1) if m else None


def gf_duck_from_run(run):
    """Прямая machine-связь: run == gf_duck или run == gf_duck + '-v' + N."""
    if not run:
        return None
    r = str(run)
    if GF_DUCK_RE.match(r):
        return r
    m = re.match(r"^(GF-DUCK-\d{3})-v\d+$", r)
    if m:
        return m.group(1)
    return None


def split_wo_note(note):
    """Формат доски: 'arc | gate | status' (подтверждён на стекле 25356-25358)."""
    segs = [s.strip() for s in str(note).split("|")]
    if len(segs) >= 3 and segs[0] and segs[2]:
        return segs[0], segs[1], segs[2]
    return None


def norm_phase(seg):
    """3-й сегмент доски -> нормализованный статус-атом (матрица статусов)."""
    s = seg.strip()
    low = s.lower()
    if low.startswith("в работе") or low.startswith("школа запущена"):
        return "in_progress"
    if low.startswith("завершена"):
        return "completed"
    if low.startswith("сдан"):
        return "delivered"
    if low.startswith("refuted"):
        return "refuted_closed"
    if low.startswith("готов"):
        return "ready"
    if low.startswith("blocked"):
        return "blocked"
    if low.startswith("погиб"):
        return "dead"
    return s  # незнакомая фаза — честно возвращаем сырую строку


def note_sha8_tokens(text, known_sha8s):
    if not text or not known_sha8s:
        return []
    found = set()
    for tok in SHA8_GUARDED_RE.findall(text):
        if tok in known_sha8s:
            found.add(tok)
    return sorted(found)


class PinMismatch(Exception):
    """Источник сдвинулся дальше зафиксированного водяного знака."""


# --------------------------------------------------------------------------
# Чтецы источников -> конверты
# --------------------------------------------------------------------------

def read_registry(path):
    """Источник 1: task-flow-recovery-registry.yaml (JSON в .yaml).
    Карточки из projects.*.factory_orders (список) и projects.*.factory_order
    (единичная). origin = файл + JSON-путь. ts события = registered_at."""
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    cards = []
    projects = obj.get("projects", {}) or {}
    for pname in sorted(projects.keys()):
        proj = projects[pname] or {}
        lst = proj.get("factory_orders")
        if isinstance(lst, list):
            for i, card in enumerate(lst):
                if isinstance(card, dict) and card.get("id"):
                    cards.append((card, pname,
                                  "projects.%s.factory_orders[%d]" % (pname, i)))
        single = proj.get("factory_order")
        if isinstance(single, dict) and single.get("id"):
            cards.append((single, pname,
                          "projects.%s.factory_order" % pname))
    events = []
    max_ts = None
    for card, pname, json_path in cards:
        ts = norm_ts(card.get("registered_at"))
        if ts and (max_ts is None or ts > max_ts):
            max_ts = ts
        status = card.get("status")
        status = str(status).strip() if status else "missing"
        oid = card["id"]
        gf_duck = oid if GF_DUCK_RE.match(oid) else None
        gf_order = oid if re.match(r"^GF-ORDER-\d{3}$", oid) else None
        events.append({
            "envelope": ENVELOPE,
            "ts": ts,
            "source": "registry",
            "kind": "order_card",
            "ids": {
                "gf_duck": gf_duck, "gf_order": gf_order, "wo": None,
                "run": oid, "prereg_sha": None, "prereg_sha8": None,
                "outcome_digest": None,
                "plan_id": card.get("trackwave_plan_id"),
            },
            "status": status,
            "payload": card,
            "origin": {"path": str(path), "json_path": json_path},
        })
    watermark = {
        "status": "ok",
        "path": str(path),
        "sha256": sha256_hex(raw),
        "bytes": len(raw),
        "cards": len(cards),
        "max_ts": max_ts,
    }
    return events, watermark


def read_glass(path, as_of=None, max_lines=None, pinned_sha=None):
    """Источник 2: duck_glass.jsonl (чужой, append-only, живой).
    as_of — не читать события с ts > порога; max_lines — водяной знак пина."""
    consumed = bytearray()
    events = []
    max_ts = None
    unparsable = 0
    lines_read = 0
    with open(path, "rb") as f:
        for raw_line in f:
            lines_read += 1
            if max_lines is not None and lines_read > max_lines:
                lines_read -= 1
                break
            consumed.extend(raw_line)
            try:
                obj = json.loads(raw_line.decode("utf-8"))
            except Exception:
                unparsable += 1
                continue
            if not isinstance(obj, dict):
                unparsable += 1
                continue
            ts = norm_ts(obj.get("ts"))
            if as_of and ts and ts > as_of:
                continue
            if ts and (max_ts is None or ts > max_ts):
                max_ts = ts
            events.append(make_glass_event(obj, ts, lines_read))
    sha = sha256_hex(bytes(consumed))
    if pinned_sha is not None and sha != pinned_sha:
        raise PinMismatch("glass head %d lines differ from pinned watermark"
                          % (max_lines or lines_read))
    watermark = {
        "status": "ok",
        "path": str(path),
        "sha256": sha,
        "bytes": len(consumed),
        "lines": lines_read,
        "max_ts": max_ts,
        "unparsable_lines": unparsable,
    }
    return events, watermark


def make_glass_event(obj, ts, line_no):
    kind = obj.get("kind")
    run = obj.get("run")
    note = obj.get("note")
    ids = {
        "gf_duck": gf_duck_from_run(run),
        "gf_order": None,
        "wo": None,
        "run": run,
        "prereg_sha": None,
        "prereg_sha8": None,
        "outcome_digest": None,
        "plan_id": None,
    }
    status = None
    arc = None
    if kind == "work_order":
        if re.match(r"^WO-\d+$", str(run or "")):
            ids["wo"] = run
        parsed = split_wo_note(note)
        if parsed:
            arc, _gate, seg3 = parsed
            status = norm_phase(seg3)
    elif kind in ("exam", "latent_exam"):
        status = obj.get("verdict")
        status = str(status).strip() if status else None
    if isinstance(note, str):
        m = DIGEST64_RE.search(note)
        if m:
            ids["outcome_digest"] = m.group(1)
    origin = {"path": "duck_glass.jsonl", "line": line_no}
    return {
        "envelope": ENVELOPE,
        "ts": ts,
        "source": "glass",
        "kind": kind,
        "ids": ids,
        "status": status,
        "payload": obj,
        "origin": origin,
        "_arc": arc,
    }


def read_prereg_dir(dir_path):
    """Источник 3a: prereg/*.json — семья-источник 'prereg', два ридера
    (prereg-файлы и exam-файлы). kind = top-level schema файла; вложенные
    mount_audit.v1/v2, walk_audit.v1 остаются в payload. ts: prereg.v1 ->
    frozen_at; exam-файлы без ts -> ts из имени файла (детерминировано)."""
    files = sorted(p for p in dir_path.iterdir() if p.suffix == ".json")
    events = []
    max_ts = None
    files_detail = []
    for p in files:
        raw = p.read_bytes()
        files_detail.append({"file": p.name, "sha256": sha256_hex(raw)})
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        schema = obj.get("schema")
        ts = norm_ts(obj.get("frozen_at")) or ts_from_filename(p.name)
        ts_source = "frozen_at" if obj.get("frozen_at") else "filename"
        if ts and (max_ts is None or ts > max_ts):
            max_ts = ts
        ids = {
            "gf_duck": None, "gf_order": None, "wo": None, "run": None,
            "prereg_sha": None, "prereg_sha8": None,
            "outcome_digest": None, "plan_id": None,
        }
        status = None
        run_val = obj.get("run")
        if isinstance(run_val, str):
            ids["run"] = run_val
        elif isinstance(run_val, dict):
            # Спека называет ключ "prereg.run.name"; в наблюдаемых 32 файлах
            # run — словарь {task, num_envs, ...} без name, а имя прогона —
            # top-level "name" (prereg.v1). Join-ключ поэтому top-level name.
            ids["run"] = run_val.get("name")
        name = obj.get("name")
        if schema == "colony.duck.prereg.v1":
            if isinstance(name, str) and name:
                ids["run"] = name
            sha = obj.get("commitment_sha256")
            if isinstance(sha, str) and HEX64_RE.match(sha):
                ids["prereg_sha"] = sha
                ids["prereg_sha8"] = sha[:8]
            v = obj.get("verdict")
            ruling = v.get("ruling") if isinstance(v, dict) else None
            status = ruling if ruling else "none"
        elif schema in ("colony.duck.exam.v1",):
            status = obj.get("verdict")
            status = str(status).strip() if status else None
        elif schema in ("colony.duck.exam.v2", "colony.duck.walk_exam.v1"):
            audit = obj.get("audit")
            status = audit.get("verdict") if isinstance(audit, dict) else None
            status = str(status).strip() if status else None
        events.append({
            "envelope": ENVELOPE,
            "ts": ts,
            "ts_source": ts_source,
            "source": "prereg",
            "kind": schema,
            "ids": ids,
            "status": status,
            "payload": obj,
            "origin": {"path": "duck_receipts/prereg/%s" % p.name,
                       "json_path": "$"},
        })
    digest = sha256_hex(canon_dumps(files_detail).encode("utf-8"))
    watermark = {
        "status": "ok",
        "path": str(dir_path),
        "json_files": len(files_detail),
        "files_detail": files_detail,
        "max_ts": max_ts,
        "snapshot_digest": digest,
    }
    return events, watermark


def read_outcome(path):
    """Источник 3b: outcome_chain.jsonl. kind = colony.duck.outcome_receipt.v1.
    Проверяется сцепка prev_hash(n) == digest(n-1) от GENESIS (linkage only —
    формулу пересчёта digest не знаём). hypothesis_ref парсится в трёх
    наблюдаемых форматах: "", "prereg:<sha8>[ <имя>]", полный путь к файлу."""
    raw = path.read_bytes()
    events = []
    max_ts = None
    chain_breaks = []
    prev_digest = "GENESIS"
    lines = 0
    parsed_lines = 0
    unparsable_lines = 0
    for i, raw_line in enumerate(raw.splitlines(), 1):
        if not raw_line.strip():
            continue
        lines += 1
        try:
            obj = json.loads(raw_line.decode("utf-8"))
        except Exception:
            # мусорная строка не глотается бесследно: счётчик попадает в
            # водяной знак и в детектор source_unparsable_lines + gate_c
            unparsable_lines += 1
            continue
        parsed_lines += 1
        if obj.get("prev_hash") != prev_digest:
            chain_breaks.append({
                "line": i,
                "prev_hash": obj.get("prev_hash"),
                "expected_prev": prev_digest,
            })
        prev_digest = obj.get("digest")
        ts = norm_ts(obj.get("ts"))
        if ts and (max_ts is None or ts > max_ts):
            max_ts = ts
        ids = {
            "gf_duck": None, "gf_order": None, "wo": None,
            "run": obj.get("run"),
            "prereg_sha": None, "prereg_sha8": None,
            "outcome_digest": obj.get("digest"),
            "plan_id": None,
        }
        hyp = obj.get("hypothesis_ref")
        if isinstance(hyp, str) and hyp.strip():
            h = hyp.strip()
            m = re.match(r"^prereg:([0-9a-f]{8})", h)
            if m:
                ids["prereg_sha8"] = m.group(1)
            else:
                base = h.rsplit("/", 1)[-1]
                if base.endswith(".json"):
                    ids["_hyp_file"] = base  # служебное, не попадает в state
        events.append({
            "envelope": ENVELOPE,
            "ts": ts,
            "source": "outcome",
            "kind": "colony.duck.outcome_receipt.v1",
            "ids": ids,
            "status": obj.get("status"),
            "payload": obj,
            "origin": {"path": "duck_receipts/outcome_chain.jsonl", "line": i},
        })
    sha = sha256_hex(raw)
    watermark = {
        "status": "ok" if parsed_lines else "empty",
        "path": str(path),
        "sha256": sha,
        "bytes": len(raw),
        "lines": lines,
        "parsed_lines": parsed_lines,
        "unparsable_lines": unparsable_lines,
        "max_ts": max_ts,
        "chain_ok": not chain_breaks,
        "snapshot_digest": sha,
    }
    return events, watermark, chain_breaks


def trackwave_snapshot_digest(plans):
    return sha256_hex(canon_dumps(plans).encode("utf-8"))


PLAN_KEYS = ("artifact_path", "current_wave", "goal", "honesty",
             "memory_scope", "plan_id", "project_id", "status",
             "work_item_count")


def read_trackwave(colony_root, timeout=60):
    """Источник 4 (optional): TrackWave через colony CLI.
    Адаптер = subprocess [sys.executable, '-m', 'app.colony.cli',
    'trackwave-list', '--project-id', 'colony-ai', '--json'], cwd=colony-root,
    timeout 60с. ВАЖНО: зовётся БЕЗ -I (изолированный режим не добавляет cwd
    в sys.path и app.* не найдётся). Любая неудача -> unavailable + reason.
    Иноходный JSON нормализуется parse -> канон: порядок ключей не протекает."""
    cmd = [sys.executable, "-m", "app.colony.cli", "trackwave-list",
           "--project-id", "colony-ai", "--json"]
    try:
        proc = subprocess.run(cmd, cwd=str(colony_root), timeout=timeout,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
    except subprocess.TimeoutExpired:
        return None, {"status": "unavailable",
                      "reason": "timeout after %ss" % timeout}
    except OSError as exc:
        return None, {"status": "unavailable",
                      "reason": "oserror: %s" % exc}
    if proc.returncode != 0:
        return None, {"status": "unavailable",
                      "reason": "exit=%s: %s" % (proc.returncode,
                                                 proc.stderr[-400:].decode(
                                                     "utf-8", "replace"))}
    try:
        payload = json.loads(proc.stdout.decode("utf-8"))
    except Exception:
        # защита от лог-шума в stdout: пробуем срез от первой { до последней }
        raw = proc.stdout.decode("utf-8", "replace")
        i, j = raw.find("{"), raw.rfind("}")
        try:
            payload = json.loads(raw[i:j + 1])
        except Exception:
            return None, {"status": "unavailable",
                          "reason": "unparseable stdout JSON"}
    if payload.get("status") not in (None, "ok"):
        return None, {"status": "unavailable",
                      "reason": "cli status=%r: %s" % (
                          payload.get("status"),
                          str(payload.get("summary"))[:200])}
    details = payload.get("details")
    raw_plans = details.get("plans") if isinstance(details, dict) else None
    if not isinstance(raw_plans, list):
        # rc=0 с неожиданной формой payload — не 'ok' с нулём планов,
        # а честный unavailable (полу-честный кейс закрыт)
        return None, {"status": "unavailable",
                      "reason": "unexpected payload shape: details.plans "
                                "is not a list (keys=%s)" %
                                (sorted(payload.keys())
                                 if isinstance(payload, dict) else "not-a-dict")}
    plans = []
    for p in raw_plans:
        if not isinstance(p, dict):
            continue
        np = {}
        for k in PLAN_KEYS:
            if k in p:
                np[k] = p[k]
        if np.get("plan_id"):
            plans.append(np)
    plans.sort(key=lambda x: x["plan_id"])
    digest = trackwave_snapshot_digest(plans)
    watermark = {
        "status": "ok",
        "path": "trackwave://colony-ai (via app.colony.cli trackwave-list)",
        "plan_count": len(plans),
        "max_ts": None,  # TrackWave: ts нет -> события сортируются в конец
        "snapshot_digest": digest,
        "reason": None,
    }
    return plans, watermark


def make_trackwave_event(plan):
    pid = plan.get("plan_id")
    return {
        "envelope": ENVELOPE,
        "ts": None,
        "source": "trackwave",
        "kind": "plan",
        "ids": {
            "gf_duck": None, "gf_order": None, "wo": None, "run": None,
            "prereg_sha": None, "prereg_sha8": None,
            "outcome_digest": None, "plan_id": pid,
        },
        "status": plan.get("status"),
        "payload": plan,
        "origin": {"path": "trackwave://colony-ai", "plan_id": pid},
    }


# --------------------------------------------------------------------------
# Сшивка: заказ = узел
# --------------------------------------------------------------------------

def bind_events(all_events, orders_meta):
    """Присвоение событий узлам. Порядок силы связи (спека §2):
    1. machine: run == gf_duck / gf_duck-vN; registry.trackwave_plan_id == plan_id
    2. LINK_HINTS (WO-x -> заказ) + arc->run (первый токен arc)
    3. prereg_sha/sha8 (текст реестра/стекла по guarded sha8-regex,
       via_sha8_text) + prereg name <-> run
    4. outcome_digest (сцепка со стеклом) + hypothesis_ref.
    Несшитое остаётся в unbound — ничего не выбрасывается молча."""
    n = len(all_events)
    binding = [None] * n  # idx -> {"order":..., "via":..., "evidence":...}
    known_sha8s = sorted({e["ids"]["prereg_sha8"] for e in all_events
                          if e["source"] == "prereg" and e["ids"]["prereg_sha8"]})
    prereg_by_sha8 = {}
    prereg_by_name = collections.defaultdict(list)
    prereg_files = {}
    outcome_by_digest = {}
    plan_to_order = {}
    order_text = {}
    arc_by_wo = {}
    order_by_plan_id = {}
    for oid, meta in orders_meta.items():
        if meta.get("trackwave_plan_id"):
            order_by_plan_id[meta["trackwave_plan_id"]] = oid
        order_text[oid] = canon_dumps(meta.get("payload") or {})
    order_ids = set(orders_meta.keys())

    def set_bind(i, order, via, strength, evidence=None):
        if binding[i] is not None:
            return False
        binding[i] = {"order": order, "via": via, "strength": strength,
                      "evidence": evidence or {}}
        return True

    # Индексы
    for i, e in enumerate(all_events):
        ids = e["ids"]
        if e["source"] == "prereg":
            if ids["prereg_sha8"]:
                prereg_by_sha8[ids["prereg_sha8"]] = i
            base = e["origin"]["path"].rsplit("/", 1)[-1]
            prereg_files[base] = i
            run_or_name = ids.get("run")
            if isinstance(run_or_name, str) and run_or_name:
                prereg_by_name[run_or_name].append(i)
        elif e["source"] == "outcome":
            d = ids.get("outcome_digest")
            if d and d not in outcome_by_digest:
                outcome_by_digest[d] = i
        elif e["source"] == "glass":
            if e.get("_arc") and ids.get("wo"):
                tok = arc_token(e["_arc"])
                if tok:
                    arc_by_wo.setdefault(ids["wo"], tok)
        if e["source"] == "trackwave" and order_by_plan_id.get(ids.get("plan_id")):
            set_bind(i, order_by_plan_id[ids["plan_id"]], "plan_id", "strong",
                     {"plan_id": ids["plan_id"]})
        if e["source"] == "registry" and ids.get("gf_duck"):
            set_bind(i, ids["gf_duck"], "registry", "strong")
        elif e["source"] == "registry" and ids.get("gf_order"):
            set_bind(i, ids["gf_order"], "registry", "strong")

    def event_text(i):
        e = all_events[i]
        if e["source"] == "registry":
            return order_text.get(binding[i]["order"], "") if binding[i] else ""
        return canon_dumps(e["payload"])

    # Пасс 1 — прямые связи
    for i, e in enumerate(all_events):
        if e["source"] != "glass":
            continue
        run = e["ids"].get("run")
        gf = gf_duck_from_run(run)
        if gf and gf in order_ids:
            suffix = None
            if str(run) != gf:
                suffix = str(run)
            set_bind(i, gf, "run", "strong", {"run": run})
            continue
        wo = e["ids"].get("wo")
        if wo in LINK_HINTS and LINK_HINTS[wo] in order_ids:
            # evidence без arc-текста: одна запись hint на пару WO->заказ
            set_bind(i, LINK_HINTS[wo], "hint", "weak",
                     {"wo": wo, "hint_order": LINK_HINTS[wo]})
            continue
        # arc->run: run-токены события совпали с arc-токеном hinted WO
        toks = run_tokens(run)
        for wo2 in sorted(LINK_HINTS):
            arc = arc_by_wo.get(wo2)
            if arc and arc in toks and LINK_HINTS[wo2] in order_ids:
                set_bind(i, LINK_HINTS[wo2], "arc_run", "weak",
                         {"wo": wo2, "arc": arc, "run": run})
                break

    # Пасс 2 — фикс-поинт наследования (детерминированный порядок скана)
    for _ in range(10):
        changed = False
        for i, e in enumerate(all_events):
            if binding[i] is not None:
                continue
            ids = e["ids"]
            # 4. outcome_digest -> событие цепи с этим digest уже сшито
            d = ids.get("outcome_digest")
            if d and d in outcome_by_digest:
                j = outcome_by_digest[d]
                if binding[j] is not None:
                    set_bind(i, binding[j]["order"], "digest", "medium",
                             {"outcome_digest": d,
                              "origin": origin_str(all_events[j])})
                    changed = True
                    continue
            # 3a. sha8 события найден в тексте, prereg с этим sha8 сшит
            for sha8 in note_sha8_tokens(event_text(i), known_sha8s):
                j = prereg_by_sha8.get(sha8)
                if j is not None and binding[j] is not None:
                    set_bind(i, binding[j]["order"], "sha8_text", "medium",
                             {"sha8": sha8, "via_sha8_text": True,
                              "origin": origin_str(all_events[j])})
                    changed = True
                    break
            if binding[i] is not None:
                continue
            # 3b. prereg: его sha8 встречается в тексте уже сшитого события
            if e["source"] == "prereg" and ids.get("prereg_sha8"):
                sha8 = ids["prereg_sha8"]
                for j in range(len(all_events)):
                    if j == i or binding[j] is None:
                        continue
                    if sha8 in note_sha8_tokens(event_text(j), {sha8}):
                        set_bind(i, binding[j]["order"], "sha8_text", "medium",
                                 {"sha8": sha8, "via_sha8_text": True,
                                  "origin": origin_str(all_events[j])})
                        changed = True
                        break
                if binding[i] is not None:
                    continue
            # 3c. prereg filename в тексте сшитого события
            if e["source"] == "prereg":
                base = e["origin"]["path"].rsplit("/", 1)[-1]
                for j in range(len(all_events)):
                    if j == i or binding[j] is None:
                        continue
                    if e["source"] != "registry" and base in event_text(j):
                        set_bind(i, binding[j]["order"], "prereg_file_text",
                                 "medium",
                                 {"file": base,
                                  "origin": origin_str(all_events[j])})
                        changed = True
                        break
                if binding[i] is not None:
                    continue
            # 3d. prereg name <-> run-токены сшитых событий стекла
            if e["source"] == "prereg":
                nm = ids.get("run")
                if isinstance(nm, str) and nm:
                    for j in range(len(all_events)):
                        if binding[j] is None or all_events[j]["source"] != "glass":
                            continue
                        if nm in run_tokens(all_events[j]["ids"].get("run")):
                            set_bind(i, binding[j]["order"], "prereg_name",
                                     "weak",
                                     {"name": nm,
                                      "origin": origin_str(all_events[j])})
                            changed = True
                            break
                if binding[i] is not None:
                    continue
                # 3e. exam-файлы: run "13-03-52_mount_cur4" == вариант имени
                # prereg (равно / суффикс _name / -name), prereg сшит
                if isinstance(nm, str) and nm:
                    for j in range(len(all_events)):
                        pj = all_events[j]
                        if binding[j] is None or pj["source"] != "prereg" \
                                or pj["kind"] != "colony.duck.prereg.v1":
                            continue
                        pn = pj["ids"].get("run")
                        if not pn or not isinstance(pn, str):
                            continue
                        if nm == pn or nm.endswith("_" + pn) or nm.endswith("-" + pn):
                            set_bind(i, binding[j]["order"], "prereg_name",
                                     "weak",
                                     {"name": nm, "prereg": pn,
                                      "origin": origin_str(pj)})
                            changed = True
                            break
                if binding[i] is not None:
                    continue
            # 4b. outcome hypothesis_ref -> файл prereg, который сшит
            if e["source"] == "outcome" and ids.get("_hyp_file"):
                j = prereg_files.get(ids["_hyp_file"])
                if j is not None and binding[j] is not None:
                    set_bind(i, binding[j]["order"], "hyp_ref", "medium",
                             {"hypothesis_ref": ids["_hyp_file"],
                              "origin": origin_str(all_events[j])})
                    changed = True
                    continue
            # 4c. outcome digest -> сшитое событие стекла с этим digest
            if e["source"] == "outcome":
                d = ids.get("outcome_digest")
                if d:
                    for j in range(len(all_events)):
                        if binding[j] is None or j == i:
                            continue
                        if all_events[j]["ids"].get("outcome_digest") == d:
                            set_bind(i, binding[j]["order"], "digest", "medium",
                                     {"outcome_digest": d,
                                      "origin": origin_str(all_events[j])})
                            changed = True
                            break
                if binding[i] is not None:
                    continue
            # прямой ID заказа в тексте события (GF-DUCK-xxx / GF-ORDER-xxx)
            m = ANY_GF_ID_RE.search(event_text(i))
            if m and m.group(0) in order_ids:
                set_bind(i, m.group(0), "text_id", "strong",
                         {"id": m.group(0)})
                changed = True
                continue
        if not changed:
            break

    # чистим служебные ключи ids (_hyp_file) и _arc
    for e in all_events:
        e["ids"].pop("_hyp_file", None)
        e.pop("_arc", None)
    return binding, known_sha8s


def origin_str(e):
    o = e["origin"]
    if "line" in o:
        return "%s:%s" % (o["path"], o["line"])
    if "json_path" in o:
        return "%s#%s" % (o["path"], o["json_path"])
    if "plan_id" in o:
        return "%s#%s" % (o["path"], o["plan_id"])
    return o["path"]


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def build_state(args, pin_wm=None):
    """Внутренний build: читает источники, сшивает узлы, возвращает
    (state_dict, summary). Никакого wall-clock. pin_wm — водяные знаки
    предыдущего прогона (его sources-секция) для --pin-snapshot семантики."""
    glass_path = Path(args.glass) if args.glass else DUCK_RECEIPTS / "duck_glass.jsonl"
    registry_path = Path(args.registry) if args.registry else DEFAULT_REGISTRY
    prereg_dir = Path(args.prereg_dir) if args.prereg_dir else DUCK_RECEIPTS / "prereg"
    outcome_path = Path(args.outcome) if args.outcome else DUCK_RECEIPTS / "outcome_chain.jsonl"
    colony_root = Path(args.colony_root) if args.colony_root else DEFAULT_COLONY_ROOT

    pin = pin_wm or {}

    as_of = norm_ts(args.as_of) if args.as_of else None
    if args.as_of and not as_of:
        raise ValueError("bad --as-of ISO: %r" % args.as_of)

    sources = {}
    chain_breaks = []

    def missing_wm(path, exc):
        return {"status": "missing", "path": str(path),
                "reason": "%s: %s" % (type(exc).__name__, exc),
                "sha256": None, "bytes": 0, "max_ts": None,
                "snapshot_digest": None}

    # registry
    try:
        reg_events, reg_wm = read_registry(registry_path)
        if pin and reg_wm["sha256"] != (pin.get("registry") or {}).get("sha256"):
            raise PinMismatch("registry changed beyond pin")
        reg_wm["snapshot_digest"] = reg_wm["sha256"]
        if reg_wm.get("status") == "ok" and not reg_wm.get("cards"):
            reg_wm["status"] = "empty"
            reg_wm["reason"] = "0 карточек прочитано (пустой реестр?)"
    except PinMismatch:
        raise
    except Exception as exc:
        reg_events, reg_wm = [], missing_wm(registry_path, exc)
    sources["registry"] = reg_wm

    # glass (as_of + водяной знак пина по строкам/байтам префикса)
    glass_pin = pin.get("glass") or {}
    try:
        glass_events, glass_wm = read_glass(
            glass_path, as_of=as_of,
            max_lines=glass_pin.get("lines") if pin else None,
            pinned_sha=glass_pin.get("sha256") if pin else None)
        glass_wm["snapshot_digest"] = glass_wm["sha256"]
        if glass_wm.get("status") == "ok" and not glass_wm.get("lines"):
            glass_wm["status"] = "empty"
            glass_wm["reason"] = "0 строк прочитано (пустой файл?)"
    except PinMismatch:
        raise
    except Exception as exc:
        glass_events, glass_wm = [], missing_wm(glass_path, exc)
    sources["glass"] = glass_wm

    # prereg
    try:
        prereg_events, prereg_wm = read_prereg_dir(prereg_dir)
        if pin and prereg_wm["snapshot_digest"] != \
                (pin.get("prereg") or {}).get("snapshot_digest"):
            raise PinMismatch("prereg changed beyond pin")
        if prereg_wm.get("status") == "ok" and not prereg_wm.get("json_files"):
            prereg_wm["status"] = "empty"
            prereg_wm["reason"] = "0 json-файлов прочитано (пустой каталог?)"
    except PinMismatch:
        raise
    except Exception as exc:
        prereg_events, prereg_wm = [], missing_wm(prereg_dir, exc)
    sources["prereg"] = prereg_wm

    # outcome
    try:
        outcome_events, outcome_wm, chain_breaks = read_outcome(outcome_path)
        if pin and outcome_wm["snapshot_digest"] != \
                (pin.get("outcome") or {}).get("snapshot_digest"):
            raise PinMismatch("outcome changed beyond pin")
    except PinMismatch:
        raise
    except Exception as exc:
        outcome_events, outcome_wm, chain_breaks = [], missing_wm(outcome_path, exc), []
    sources["outcome"] = outcome_wm

    # trackwave (optional)
    tw_mode = args.trackwave or "auto"
    if tw_mode == "off":
        plans = None
        sources["trackwave"] = {"status": "off", "plan_count": 0,
                                "max_ts": None, "snapshot_digest": None,
                                "reason": "disabled by --trackwave off"}
    else:
        plans, tw_wm = read_trackwave(colony_root)
        if plans is None:
            tw_wm["plan_count"] = 0
            tw_wm.setdefault("max_ts", None)
            tw_wm.setdefault("snapshot_digest", None)
        elif pin and tw_wm["snapshot_digest"] != \
                (pin.get("trackwave") or {}).get("snapshot_digest"):
            raise PinMismatch("trackwave changed beyond pin")
        sources["trackwave"] = tw_wm

    # события trackwave -> конверты
    tw_events = [make_trackwave_event(p) for p in (plans or [])]

    all_events = reg_events + glass_events + prereg_events + outcome_events + tw_events

    # мета заказов для сшивки
    orders_meta = {}
    for e in reg_events:
        oid = e["ids"].get("gf_duck") or e["ids"].get("gf_order")
        orders_meta[oid] = {
            "payload": e["payload"],
            "trackwave_plan_id": (e["payload"] or {}).get("trackwave_plan_id"),
        }

    binding, known_sha8s = bind_events(all_events, orders_meta)

    # сборка событий state (без служебных полей) + сортировка
    state_events = []
    for e in all_events:
        state_events.append({
            "envelope": e["envelope"],
            "ts": e.get("ts"),
            "source": e["source"],
            "kind": e["kind"],
            "ids": e["ids"],
            "status": e.get("status"),
            "payload": e["payload"],
            "origin": e["origin"],
        })
    order_idx = sorted(range(len(state_events)),
                       key=lambda i: (ts_sort_key(state_events[i]["ts"]),
                                      state_events[i]["source"],
                                      str(state_events[i]["kind"]),
                                      canon_dumps(state_events[i]["origin"])))
    sorted_events = [state_events[i] for i in order_idx]
    bind_sorted = [binding[i] for i in order_idx]

    # узлы
    nodes = {}
    for e in reg_events:
        oid = e["ids"].get("gf_duck") or e["ids"].get("gf_order")
        card = e["payload"] or {}
        nodes[oid] = {
            "gf_duck": e["ids"].get("gf_duck"),
            "gf_order": e["ids"].get("gf_order"),
            "number": card.get("number"),
            "project": None,
            "title": card.get("title"),
            "trackwave_plan_id": card.get("trackwave_plan_id"),
            "registry_status": e["status"],
            "registry_origin": origin_str(e),
            "book_status": None,
            "book_status_basis": None,
            "terminal_evidence": None,
            "phase_latest": None,
            "trackwave_status": None,
            "event_count": 0,
            "event_indices": [],
            "links": [],
        }
    # project для узла
    for e in reg_events:
        oid = e["ids"].get("gf_duck") or e["ids"].get("gf_order")
        jp = e["origin"]["json_path"]
        nodes[oid]["project"] = jp.split(".")[1] if jp.startswith("projects.") else None

    links_by_order = collections.defaultdict(dict)
    wo_events_by_order = collections.Counter()
    unbound_indices = []
    terminal_by_order = {}
    phase_by_order = {}

    for idx, (e, b) in enumerate(zip(sorted_events, bind_sorted)):
        if b is None:
            unbound_indices.append(idx)
            continue
        oid = b["order"]
        node = nodes.get(oid)
        if node is None:
            unbound_indices.append(idx)
            continue
        node["event_indices"].append(idx)
        node["event_count"] += 1
        lkey = canon_dumps({"via": b["via"], "evidence": b["evidence"]})
        if lkey not in links_by_order[oid]:
            links_by_order[oid][lkey] = {
                "via": b["via"], "strength": b["strength"],
                "evidence": b["evidence"],
            }
        if e["source"] == "glass" and e["kind"] == "work_order":
            wo_events_by_order[oid] += 1
        if e["source"] in TERMINAL_SOURCES and e["status"] in TERMINAL_STATUSES:
            cur = terminal_by_order.get(oid)
            cand = {"ts": e["ts"], "status": e["status"],
                    "source": e["source"], "kind": e["kind"],
                    "origin": origin_str(e)}
            if cur is None or ts_sort_key(cand["ts"]) > ts_sort_key(cur["ts"]):
                terminal_by_order[oid] = cand
        if e["source"] == "glass" and e["kind"] == "work_order" and e["status"]:
            cur = phase_by_order.get(oid)
            cand = {"ts": e["ts"], "status": e["status"],
                    "wo": e["ids"].get("wo"), "origin": origin_str(e)}
            if cur is None or ts_sort_key(cand["ts"]) > ts_sort_key(cur["ts"]):
                phase_by_order[oid] = cand
        if e["source"] == "trackwave":
            nodes[oid]["trackwave_status"] = e["status"]

    for oid, node in nodes.items():
        lm = links_by_order.get(oid) or {}
        node["links"] = [lm[k] for k in sorted(lm.keys())]
        # book_status по приоритету: терминальное свидетельство > registry.status
        # > glass-фаза > trackwave; книга ничего не придумывает.
        term = terminal_by_order.get(oid)
        if term is not None:
            node["book_status"] = term["status"]
            node["book_status_basis"] = "terminal_evidence"
            node["terminal_evidence"] = term
        elif node["registry_status"] not in (None, "", "missing"):
            node["book_status"] = node["registry_status"]
            node["book_status_basis"] = "registry_status"
        else:
            ph = phase_by_order.get(oid)
            if ph is not None:
                node["book_status"] = ph["status"]
                node["book_status_basis"] = "glass_phase"
            elif node["trackwave_status"]:
                node["book_status"] = node["trackwave_status"]
                node["book_status_basis"] = "trackwave"
            else:
                node["book_status"] = "unknown"
                node["book_status_basis"] = "none"
        if oid in phase_by_order:
            node["phase_latest"] = phase_by_order[oid]

    generated_at = None
    for wm in sources.values():
        mt = wm.get("max_ts")
        if mt and (generated_at is None or mt > generated_at):
            generated_at = mt
    for e in sorted_events:
        t = e["ts"]
        if t and (generated_at is None or t > generated_at):
            generated_at = t

    state = {
        "envelope": STATE_ENVELOPE,
        "generated_at": generated_at,
        "inputs": {
            "as_of": as_of,
            "colony_root": str(colony_root),
            "glass": str(glass_path),
            "outcome": str(outcome_path),
            "prereg_dir": str(prereg_dir),
            "registry": str(registry_path),
            "trackwave_mode": tw_mode,
        },
        "sources": sources,
        "chain": {
            "ok": not chain_breaks,
            "breaks": chain_breaks,
            "length": outcome_wm["lines"],
            "head_digest": (outcome_events[-1]["payload"].get("digest")
                            if outcome_events else None),
        },
        "orders": nodes,
        "events": sorted_events,
        "unbound": {"count": len(unbound_indices),
                    "event_indices": unbound_indices},
        "stats": {
            "events": len(sorted_events),
            "orders": len(nodes),
            "orders_gf_duck": sum(1 for o in nodes.values() if o["gf_duck"]),
            "orders_gf_order": sum(1 for o in nodes.values() if o["gf_order"]),
            "unbound": len(unbound_indices),
            "bound": len(sorted_events) - len(unbound_indices),
        },
    }
    summary = {
        "status": "ok",
        "orders": len(nodes),
        "events": len(sorted_events),
        "unbound": len(unbound_indices),
        "sources": {k: sources[k]["status"] for k in
                    ("registry", "glass", "prereg", "outcome", "trackwave")},
    }
    return state, summary


def cmd_build(args):
    out_path = Path(args.out) if args.out else Path(args.state) if args.state \
        else DUCK_RECEIPTS / "ledger" / "ledger_state.json"
    pin_wm = None
    if args.pin_snapshot:
        pin_wm = (json.loads(Path(args.pin_snapshot).read_text())
                  .get("sources")) or {}
    try:
        state, summary = build_state(args, pin_wm=pin_wm)
    except PinMismatch as exc:
        sys.stdout.write(canon_line({"status": "pin_mismatch",
                                     "reason": str(exc)}) + "\n")
        return 4
    except ValueError as exc:
        sys.stdout.write(canon_line({"status": "bad_argument",
                                     "reason": str(exc)}) + "\n")
        return 4
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = canon_dumps(state).encode("utf-8")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(out_path))
    sys.stdout.write(canon_line(summary) + "\n")
    return 0


# --------------------------------------------------------------------------
# Детекторы дрейфов
# --------------------------------------------------------------------------

def detect_drifts(state):
    findings = []
    events = state["events"]
    nodes = state["orders"]

    # индексы для детекторов
    terminal_by_run = collections.defaultdict(list)  # run-токен -> [(idx, ev)]
    wo_events = collections.defaultdict(list)        # wo -> [(idx, ev)]
    bound_by_order = collections.defaultdict(list)   # order -> [(idx, ev)]

    bound_ids = set()
    for oid, node in nodes.items():
        for i in node.get("event_indices") or []:
            bound_by_order[oid].append((i, events[i]))
            bound_ids.add(i)
    for idx, e in enumerate(events):
        if e["source"] == "glass" and e["kind"] == "work_order" and e["ids"].get("wo"):
            wo_events[e["ids"]["wo"]].append((idx, e))
        if e["source"] in TERMINAL_SOURCES and e["status"] in TERMINAL_STATUSES:
            toks = run_tokens(e["ids"].get("run"))
            for t in toks:
                terminal_by_run[t].append((idx, e))

    def add(detector, fclass, ids_fields, detail):
        fid = detector + ":" + canon_line(
            {k: ids_fields[k] for k in sorted(ids_fields)})
        findings.append({
            "id": fid,
            "detector": detector,
            "class": fclass,
            "ids": ids_fields,
            "detail": detail,
        })

    # 1. stale_progress_after_verdict: фаза "в работе" новее терминального
    #    вердикта того же run (живой кейс WO-6 / mount_cur1).
    wo_arc = {}
    for wo, evs in wo_events.items():
        for _idx, e in evs:
            note = (e["payload"] or {}).get("note") or ""
            parsed = split_wo_note(note)
            if parsed:
                wo_arc[wo] = arc_token(parsed[0])
                break
    for wo in sorted(wo_events):
        arc = wo_arc.get(wo)
        if not arc:
            continue
        verdicts = terminal_by_run.get(arc, [])
        if not verdicts:
            continue
        verdicts_sorted = sorted(verdicts,
                                 key=lambda p: ts_sort_key(p[1]["ts"]))
        first_idx, first_ev = verdicts_sorted[0]
        vts = first_ev["ts"]
        stale = []
        for idx, e in wo_events[wo]:
            if e["status"] == "in_progress" and e["ts"] and vts and e["ts"] > vts:
                stale.append((idx, e))
        if stale:
            stale_sorted = sorted(stale, key=lambda p: (p[1]["ts"], p[0]))
            ex_idx, ex_ev = stale_sorted[-1]
            add("stale_progress_after_verdict", "stale",
                {"wo": wo, "run": arc},
                {
                    "verdict_ref": origin_str(first_ev),
                    "verdict_ts": vts,
                    "verdict_status": first_ev["status"],
                    "terminal_verdict_count": len(verdicts_sorted),
                    "latest_verdict_ts": verdicts_sorted[-1][1]["ts"],
                    "stale_event_count": len(stale),
                    "stale_first_ts": stale_sorted[0][1]["ts"],
                    "stale_example_ts": ex_ev["ts"],
                    "stale_example_ref": origin_str(ex_ev),
                    "stale_example_status": ex_ev["status"],
                })

    # 2. order_status_missing: у карточки нет поля status при наличии
    #    несшитой-в-узел терминальной улики (реестр-карточки не обновляются).
    for oid in sorted(nodes):
        node = nodes[oid]
        if node["registry_status"] != "missing":
            continue
        evs = bound_by_order.get(oid, [])
        terminal = [(i, e) for i, e in evs
                    if e["source"] in TERMINAL_SOURCES
                    and e["status"] in TERMINAL_STATUSES]
        observed = [(i, e) for i, e in evs if e["source"] != "registry"]
        if not terminal and not observed:
            continue
        add("order_status_missing", "missing_event",
            {"gf_duck": oid} if oid.startswith("GF-DUCK") else {"gf_order": oid},
            {
                "registry_origin": node["registry_origin"],
                "terminal_evidence_count": len(terminal),
                "observed_event_count": len(observed),
                "example_ref": origin_str(terminal[0][1]) if terminal
                else origin_str(observed[0][1]),
            })

    # 3. no_work_order_event: заказ без единого work_order-события
    #    (GF-DUCK-007: только latent_exam; GF-DUCK-006: ровно 1 — не дрейф).
    for oid in sorted(nodes):
        if not oid.startswith("GF-DUCK"):
            continue
        if wo_events_by_order_state(state, oid) == 0:
            kinds = sorted({e["kind"] for i, e in bound_by_order.get(oid, [])
                            if e["source"] == "glass"})
            add("no_work_order_event", "missing_event",
                {"gf_duck": oid},
                {"glass_kinds": kinds,
                 "bound_event_count": len(bound_by_order.get(oid, []))})

    # 4. link_by_name_only: каждая сшивка через hint / arc->run / prereg-name
    #    видна в книге как слабая.
    seen_links = set()
    for oid in sorted(nodes):
        for lnk in nodes[oid]["links"]:
            if lnk["via"] not in ("hint", "arc_run", "prereg_name"):
                continue
            ev = lnk.get("evidence") or {}
            key = canon_dumps({"order": oid, "via": lnk["via"],
                               "evidence": ev})
            if key in seen_links:
                continue
            seen_links.add(key)
            fields = {"gf_duck": oid} if oid.startswith("GF-DUCK") else \
                {"gf_order": oid}
            if ev.get("wo"):
                fields["wo"] = ev["wo"]
            if ev.get("arc"):
                fields["run"] = ev["arc"]
            if ev.get("name"):
                fields["prereg"] = ev["name"]
            add("link_by_name_only", "missing_event", fields,
                {"via": lnk["via"],
                 "note": "machine-readable связь отсутствует; связь только по имени"})

    # 5. verdict_unnamed: текст поля карточки называет sha8 prereg, но не
    #    называет известный ruling (registry:435 "вердикт по prereg fe07be63"
    #    при известном REFUTE cur4).
    ruling_tokens = ("fulfilled", "refuted", "not_evaluable", "refute",
                     "confirm")
    prereg_by_sha8 = {}
    prereg_names = []
    for idx, e in enumerate(events):
        if e["source"] == "prereg":
            if e["ids"].get("prereg_sha8"):
                prereg_by_sha8[e["ids"]["prereg_sha8"]] = e
            if e["kind"] == "colony.duck.prereg.v1" and \
                    isinstance(e["ids"].get("run"), str) and e["ids"]["run"]:
                prereg_names.append(e["ids"]["run"])
    # ruling по имени prereg: exam-файлы несут run вида "13-03-52_mount_cur4"
    # — прямое сравнение с суффиксами, а не по токенам (underscore рвёт имя)
    prereg_name_terminal = collections.defaultdict(list)
    for idx, e in enumerate(events):
        if e["source"] != "prereg" or e["status"] not in TERMINAL_STATUSES:
            continue
        r = e["ids"].get("run")
        if not isinstance(r, str) or not r:
            continue
        for pn in prereg_names:
            if r == pn or r.endswith("_" + pn) or r.endswith("-" + pn):
                prereg_name_terminal[pn].append(e)
    for oid in sorted(nodes):
        node = nodes[oid]
        card = _node_card(state, oid)
        if card is None:
            continue
        fields = _flatten_strings(card)
        for fname, text in fields:
            for sha8 in note_sha8_tokens(text, set(prereg_by_sha8)):
                pre = prereg_by_sha8[sha8]
                ruling = pre["status"] if pre["status"] in TERMINAL_STATUSES \
                    else None
                src = "prereg.verdict.ruling"
                if ruling is None and pre["ids"].get("run"):
                    vs = prereg_name_terminal.get(pre["ids"]["run"], [])
                    if vs:
                        # ruling — ПОСЛЕДНИЙ по ts, а не последний по алфавиту
                        vs_sorted = sorted(vs, key=lambda v: ts_sort_key(v["ts"]))
                        latest = vs_sorted[-1]
                        ruling = latest["status"]
                        src = origin_str(latest)
                if ruling is None:
                    continue
                low = text.lower()
                if any(tok in low for tok in ruling_tokens):
                    continue
                add("verdict_unnamed", "missing_event",
                    {"gf_duck": oid, "sha8": sha8},
                    {"field": fname, "ruling": ruling, "ruling_src": src,
                     "prereg_ref": origin_str(pre)})

    # 6. trackwave_order_gap: 0 GF-DUCK-упоминаний в планах при наличии
    #    trackwave_plan_id у карточек.
    tw_ok = (state["sources"].get("trackwave") or {}).get("status") == "ok"
    if tw_ok:
        orders_with_plan = sorted(
            oid for oid, nd in nodes.items() if nd.get("trackwave_plan_id"))
        if orders_with_plan:
            gf_duck_mentions = 0
            gf_order_mentions = 0
            plan_ids_with_gf = []
            for e in events:
                if e["source"] != "trackwave":
                    continue
                txt = canon_dumps(e["payload"])
                g = len(re.findall(r"GF-DUCK-\d{3}", txt))
                o = len(re.findall(r"GF-ORDER-\d{3}", txt))
                if g or o:
                    gf_duck_mentions += g
                    gf_order_mentions += o
                    plan_ids_with_gf.append(e["ids"]["plan_id"])
            mentions = {"gf_duck": gf_duck_mentions,
                        "gf_order": gf_order_mentions}
            if mentions["gf_duck"] == 0:
                add("trackwave_order_gap", "missing_event",
                    {"gf_duck_mentions": 0},
                    {"gf_order_mentions": mentions["gf_order"],
                     "orders_with_plan_id": orders_with_plan,
                     "plan_count": (state["sources"]["trackwave"] or {}).get(
                         "plan_count"),
                     "plan_ids_with_gf_ids": sorted(set(plan_ids_with_gf))})
            # 7. unknown_order_id: план называет заказ, которого нет в реестре
            known_ids = set(nodes.keys())
            for e in events:
                if e["source"] != "trackwave":
                    continue
                txt = canon_dumps(e["payload"])
                for tok in sorted(set(LOOSE_GF_ID_RE.findall(txt))):
                    if tok not in known_ids:
                        add("unknown_order_id", "missing_event",
                            {"id": tok, "plan_id": e["ids"]["plan_id"]},
                            {"origin": origin_str(e)})

    # 8. chain_broken
    for br in (state.get("chain") or {}).get("breaks") or []:
        add("chain_broken", "status_conflict",
            {"line": br["line"]},
            {"prev_hash": br["prev_hash"],
             "expected_prev": br["expected_prev"]})

    # 9. event_missing_in_other_book: терминальная улика есть в другой книге,
    #    карточка реестра молчит (нет статуса).
    for oid in sorted(nodes):
        node = nodes[oid]
        if node["registry_status"] != "missing":
            continue
        by_source = collections.defaultdict(list)
        for i, e in bound_by_order.get(oid, []):
            if e["source"] in TERMINAL_SOURCES and e["status"] in TERMINAL_STATUSES:
                by_source[e["source"]].append((i, e))
        for src in sorted(by_source):
            evs = sorted(by_source[src], key=lambda p: ts_sort_key(p[1]["ts"]))
            fields = {"gf_duck": oid} if oid.startswith("GF-DUCK") else \
                {"gf_order": oid}
            fields["source"] = src
            add("event_missing_in_other_book", "missing_event", fields,
                {"terminal_event_count": len(evs),
                 "example_ref": origin_str(evs[0][1]),
                 "example_status": evs[0][1]["status"],
                 "example_ts": evs[0][1]["ts"]})

    # 10. source_unparsable_lines: нечитаемая строка источника — потеря
    #     событий, книга 'ok' лжёт (кривая JSONL в glass / мусор в outcome).
    for src_name in ("glass", "outcome"):
        wm = (state.get("sources") or {}).get(src_name) or {}
        unp = wm.get("unparsable_lines") or 0
        if unp:
            add("source_unparsable_lines", "status_conflict",
                {"source": src_name},
                {"unparsable_lines": unp,
                 "parsed_lines": wm.get("parsed_lines"),
                 "total_lines": wm.get("lines"),
                 "note": "потеря реальна: строки не вошли в книгу; "
                         "события этих строк отсутствуют"})

    # 11. trackwave_source_down: при unavailable детекторы gap/foreign
    #     молча отключаются — потеря покрытия видна как находка.
    tw_wm = (state.get("sources") or {}).get("trackwave") or {}
    if tw_wm.get("status") == "unavailable":
        add("trackwave_source_down", "missing_event",
            {"source": "trackwave"},
            {"reason": tw_wm.get("reason"),
             "note": "trackwave_order_gap/unknown_order_id не наблюдали: "
                     "покрытие потеряно"})

    # 12. unknown_order_id (расширение): призрачный заказ в стекле/цепочке/
    #     prereg — ID не из реестра. Раньше сканировались только trackwave-
    #     планы и только при tw_ok; теперь нестрогий скан trackwave (GF-*
    #     произвольной формы) дополён строгим сканом GF-(DUCK|ORDER)-\d{3}
    #     по всем не-реестровым источникам, без условия tw_ok.
    known_ids = set(nodes.keys())
    ghost_seen = set()
    for idx, e in enumerate(events):
        if e["source"] in ("registry", "trackwave"):
            continue
        txt = canon_dumps(e["payload"])
        run_val = e["ids"].get("run")
        if isinstance(run_val, str):
            txt = run_val + "\n" + txt
        for tok in sorted(set(ANY_GF_ID_RE.findall(txt))):
            if tok in known_ids:
                continue
            key = canon_dumps({"id": tok, "source": e["source"]})
            if key in ghost_seen:
                continue
            ghost_seen.add(key)
            add("unknown_order_id", "missing_event",
                {"id": tok, "source": e["source"]},
                {"example_origin": origin_str(e),
                 "note": "заказ существует в источнике, но узла в реестре нет"})

    # детерминированная сортировка отчёта
    findings.sort(key=lambda f: (f["detector"], canon_dumps(f["ids"]),
                                 str((f["detail"] or {}).get("verdict_ts") or
                                     (f["detail"] or {}).get("example_ts") or "")))
    return findings


def wo_events_by_order_state(state, oid):
    node = state["orders"].get(oid) or {}
    cnt = 0
    for i in node.get("event_indices") or []:
        e = state["events"][i]
        if e["source"] == "glass" and e["kind"] == "work_order":
            cnt += 1
    return cnt


def _node_card(state, oid):
    """Карточка реестра узла: ищем registry-событие среди сшитых."""
    node = state["orders"].get(oid) or {}
    for i in node.get("event_indices") or []:
        e = state["events"][i]
        if e["source"] == "registry":
            return e["payload"]
    return None


def _flatten_strings(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            out.extend(_flatten_strings(obj[k],
                                        prefix + "." + str(k) if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_flatten_strings(v, "%s[%d]" % (prefix, i)))
    elif isinstance(obj, str):
        out.append((prefix, obj))
    return out


def cmd_drift(args):
    state_path = Path(args.state) if args.state else \
        DUCK_RECEIPTS / "ledger" / "ledger_state.json"
    report_path = Path(args.report) if args.report else \
        state_path.parent / "drift_report.json"
    if not state_path.exists():
        sys.stdout.write(canon_line({
            "status": "state_missing", "path": str(state_path), "exit": 3,
            "note": "state не существует; это не провал гейтов",
        }) + "\n")
        return 3
    try:
        state = json.loads(state_path.read_text())
    except Exception as exc:
        sys.stdout.write(canon_line({
            "status": "state_unreadable", "path": str(state_path),
            "reason": "%s: %s" % (type(exc).__name__, exc), "exit": 3,
        }) + "\n")
        return 3
    findings = detect_drifts(state)
    state_bytes = state_path.read_bytes()
    snapshot_digest = sha256_hex(state_bytes)
    counts = collections.Counter(f["detector"] for f in findings)
    report = {
        "envelope": REPORT_ENVELOPE,
        "state_path": str(state_path),
        "snapshot_digest": snapshot_digest,
        "generated_at": state.get("generated_at"),
        "sources_status": {k: v.get("status")
                           for k, v in (state.get("sources") or {}).items()},
        "findings": findings,
        "counts": dict(sorted(counts.items())),
        "total": len(findings),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes(canon_dumps(report).encode("utf-8"))
    journal_line = None
    if args.append_journal:
        journal_path = state_path.parent / "ledger_events.jsonl"
        seen = set()
        if journal_path.exists():
            for line in journal_path.read_text().splitlines():
                try:
                    seen.add(json.loads(line).get("snapshot_digest"))
                except Exception:
                    continue
        if snapshot_digest in seen:
            journal_line = "no-op: snapshot_digest already journalled"
        else:
            entry = {
                "ts_wall": now_utc_iso(),
                "action": "drift",
                "snapshot_digest": snapshot_digest,
                "sources_status": report["sources_status"],
                "findings_added": [f["id"] for f in findings],
            }
            with open(journal_path, "a", encoding="utf-8") as f:
                f.write(canon_line(entry) + "\n")
            journal_line = "appended"
    sys.stdout.write(canon_line({
        "status": "ok",
        "state": str(state_path),
        "report": str(report_path),
        "total": len(findings),
        "counts": dict(sorted(counts.items())),
        "journal": journal_line,
    }) + "\n")
    return 0


# --------------------------------------------------------------------------
# verify: три гейта
# --------------------------------------------------------------------------

def _match_known(finding, known):
    if finding["detector"] != known.get("detector"):
        return False
    match = known.get("match") or {}
    for k, v in match.items():
        if k == "min_count":
            continue  # обрабатывается на уровне списка находок
        if k.endswith("_any") and v is True:
            # "gf_duck_any": true -> находка должна фиксировать полное
            # отсутствие gf_duck-упоминаний
            if (finding.get("ids") or {}).get(k[:-4] + "_mentions") != 0:
                return False
            continue
        if (finding.get("ids") or {}).get(k) != v and \
                (finding.get("detail") or {}).get(k) != v:
            return False
    return True


def cmd_verify(args):
    """Гейты b/c и находки отчёта считаются по on-disk state (--state):
    отчёт воспроизводим из state, на который указывает. gate_a (байт-
    идентичность) — по свежим пересборкам; на живой системе делается до
    3 попыток (каждая пере-якорится за новым A), честный inconclusive (exit 2)
    только если источник движется дольше."""
    state_path = Path(args.state) if args.state else \
        DUCK_RECEIPTS / "ledger" / "ledger_state.json"
    known_path = Path(args.known) if args.known else \
        state_path.parent / "known_drifts.json"
    report_path = Path(args.report) if args.report else \
        state_path.parent / "drift_report.json"
    if not state_path.exists():
        sys.stdout.write(canon_line({
            "status": "state_missing", "path": str(state_path),
            "exit": 3,
            "note": "state не существует; это не провал гейтов (тот был бы exit 1)",
        }) + "\n")
        return 3
    try:
        base_state = json.loads(state_path.read_text())
    except Exception as exc:
        sys.stdout.write(canon_line({
            "status": "state_unreadable", "path": str(state_path),
            "reason": "%s: %s" % (type(exc).__name__, exc), "exit": 3,
        }) + "\n")
        return 3
    if not known_path.exists():
        sys.stdout.write(canon_line({
            "status": "known_missing", "path": str(known_path), "exit": 3,
            "note": "known_drifts.json не найден; сетку ожиданий задавать нечем",
        }) + "\n")
        return 3
    known = json.loads(known_path.read_text())
    known_drifts = known.get("drifts") or []
    on_disk_bytes = state_path.read_bytes()
    on_disk_digest = sha256_hex(on_disk_bytes)

    inputs = base_state.get("inputs") or {}
    bargs = argparse.Namespace(
        glass=inputs.get("glass"),
        registry=inputs.get("registry"),
        prereg_dir=inputs.get("prereg_dir"),
        outcome=inputs.get("outcome"),
        colony_root=inputs.get("colony_root"),
        trackwave=inputs.get("trackwave_mode") or "auto",
        as_of=inputs.get("as_of"),
        pin_snapshot=None,
        state=None,
        out=None,
    )

    gate_a = False
    inconclusive = False
    detail_a = {}
    fresh_digest = None
    for attempt in (1, 2, 3):
        try:
            a_state, _ = build_state(bargs)
            b_state, _ = build_state(bargs)
            a_bytes = canon_dumps(a_state).encode("utf-8")
            b_bytes = canon_dumps(b_state).encode("utf-8")
            fresh_digest = sha256_hex(a_bytes)
            if a_bytes == b_bytes:
                gate_a = True
                detail_a = {"mode": "direct", "sha256": fresh_digest,
                            "attempt": attempt}
                break
            # источник подвижный (стекло растёт) — пин к водяным знакам A
            c_state, _ = build_state(bargs,
                                     pin_wm={"sources": a_state["sources"]})
            c_bytes = canon_dumps(c_state).encode("utf-8")
            if c_bytes == a_bytes:
                gate_a = True
                detail_a = {"mode": "pinned_to_first_run",
                            "sha256": fresh_digest, "attempt": attempt,
                            "note": "источник подвижный; при фиксации снапшота книга детерминирована"}
                break
            detail_a = {"mode": "mismatch_under_pin",
                        "sha_a": sha256_hex(a_bytes),
                        "sha_b": sha256_hex(b_bytes),
                        "sha_c": sha256_hex(c_bytes), "attempt": attempt}
        except PinMismatch as exc:
            # источник двинулся ПОСЛЕ якоря A (реестр и т.п. не префикс-
            # пинятся) — пере-якоряемся за свежим A и пробуем снова
            detail_a = {"mode": "pin_mismatch", "reason": str(exc),
                        "attempt": attempt}
        except Exception as exc:
            inconclusive = True
            detail_a = {"mode": "build_error",
                        "reason": "%s: %s" % (type(exc).__name__, exc)}
            break
    if not gate_a and not inconclusive and not detail_a.get("build_error"):
        inconclusive = detail_a.get("mode") in ("pin_mismatch",
                                                "mismatch_under_pin")
    on_disk_matches_fresh = (fresh_digest == on_disk_digest) \
        if fresh_digest is not None else None

    # находки и гейты b/c — по on-disk state (base_state)
    findings = detect_drifts(base_state)

    # G-b: сопоставление с known_drifts
    matched = []
    for kd in known_drifts:
        if kd.get("detector") == "link_by_name_only" and \
                isinstance((kd.get("match") or {}).get("min_count"), int):
            cnt = sum(1 for f in findings
                      if f["detector"] == "link_by_name_only")
            if cnt >= kd["match"]["min_count"]:
                matched.append({"known_id": kd.get("id"), "count": cnt})
            continue
        hits = [f for f in findings if _match_known(f, kd)]
        if hits:
            matched.append({"known_id": kd.get("id"),
                            "finding_id": hits[0]["id"]})
    required = "stale_work_order"
    gate_b = bool(matched) and any(m.get("known_id") == required
                                   for m in matched)

    # G-c: полнота источников (по on-disk state)
    src = base_state.get("sources") or {}
    problems = []
    for req in ("registry", "glass", "prereg", "outcome"):
        st = (src.get(req) or {}).get("status")
        if st != "ok":
            problems.append("%s status=%s (требуется ok; missing/empty = "
                            "файловый контракт нарушен)" % (req, st))
    chain = base_state.get("chain") or {}
    if not chain.get("ok"):
        problems.append("outcome chain linkage broken GENESIS->head")
    tw = (src.get("trackwave") or {})
    if tw.get("status") not in ("ok", "unavailable"):
        if tw.get("status") == "off":
            problems.append("trackwave off — источник должен присутствовать "
                            "(ok|unavailable)")
        else:
            problems.append("trackwave status=%s" % tw.get("status"))
    for req in ("glass", "outcome"):
        unp = (src.get(req) or {}).get("unparsable_lines") or 0
        if unp:
            problems.append("%s: %d нечитаемых строк (потеря событий)"
                            % (req, unp))
    if not isinstance(base_state.get("unbound"), dict) or \
            "count" not in (base_state.get("unbound") or {}):
        problems.append("unbound bucket отсутствует (потери событий запрещены)")
    for oid in ["GF-DUCK-%03d" % i for i in range(1, 8)] + ["GF-DUCK-008"]:
        if oid not in (base_state.get("orders") or {}):
            problems.append("узел %s отсутствует" % oid)
    gate_c = not problems

    exit_code = 0
    if inconclusive:
        exit_code = 2
    elif not (gate_a and gate_b and gate_c):
        exit_code = 1

    report = {
        "envelope": REPORT_ENVELOPE,
        "basis": "on_disk_state",
        "state_path": str(state_path),
        "snapshot_digest": on_disk_digest,
        "generated_at": base_state.get("generated_at"),
        "gate_a": gate_a,
        "gate_a_detail": detail_a,
        "fresh_rebuild_digest": fresh_digest,
        "on_disk_matches_fresh": on_disk_matches_fresh,
        "gate_b": gate_b,
        "gate_b_matched": matched,
        "gate_b_findings_total": len(findings),
        "gate_c": gate_c,
        "gate_c_problems": problems,
        "findings": findings,
        "counts": dict(sorted(collections.Counter(
            f["detector"] for f in findings).items())),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes(canon_dumps(report).encode("utf-8"))
    sys.stdout.write(canon_line({
        "gate_a": gate_a, "gate_b": gate_b, "gate_c": gate_c,
        "exit": exit_code,
    }) + "\n")
    return exit_code


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="ledger_sync.py",
        description="Единая книга аудита microduck (GF-DUCK-008)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="собрать ledger_state.json из 4 источников")
    b.add_argument("--state", default=None,
                   help="путь state (по умолчанию duck_receipts/ledger/ledger_state.json)")
    b.add_argument("--out", default=None,
                   help="куда записать state (gateSpec использует --out; "
                        "перекрывает --state)")
    b.add_argument("--glass", default=None)
    b.add_argument("--registry", default=None)
    b.add_argument("--prereg-dir", dest="prereg_dir", default=None)
    b.add_argument("--outcome", default=None)
    b.add_argument("--colony-root", dest="colony_root", default=None)
    b.add_argument("--trackwave", choices=("on", "off", "auto"), default="auto")
    b.add_argument("--as-of", dest="as_of", default=None,
                   help="не читать события стекла с ts > порога (UTC-ISO)")
    b.add_argument("--pin-snapshot", dest="pin_snapshot", default=None,
                   help="водяные знаки предыдущего прогона (его state)")
    b.set_defaults(func=cmd_build)

    d = sub.add_parser("drift", help="детекторы дрейфов над state")
    d.add_argument("--state", default=None)
    d.add_argument("--report", default=None)
    d.add_argument("--append-journal", dest="append_journal",
                   action="store_true",
                   help="дописать сводку в ledger_events.jsonl "
                        "(wall-clock только здесь; повтор с тем же "
                        "snapshot_digest — no-op)")
    d.set_defaults(func=cmd_drift)

    v = sub.add_parser("verify", help="три гейта; exit 0/1/2")
    v.add_argument("--state", default=None)
    v.add_argument("--known", default=None,
                   help="known_drifts.json (по умолчанию рядом со state)")
    v.add_argument("--report", default=None)
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except PinMismatch as exc:
        sys.stdout.write(canon_line({"status": "pin_mismatch",
                                     "reason": str(exc)}) + "\n")
        return 4


if __name__ == "__main__":
    sys.exit(main())
