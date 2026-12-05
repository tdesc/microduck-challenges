# Единая книга аудита microduck — отчёт о дрейфах (GF-DUCK-008)

Человекочитаемая проекция `ledger_state.json` / `drift_report.json`; 
каноническим состоянием остаётся JSON — этот файл производный.

## Meta

| Поле | Значение |
|---|---|
| Запинено run.id | `dwfrun-a21d4860-f855-42c5-975c-64cf65823961` |
| Снапшот state | `sha256:3fb98320577e761f16721db42ac6941cb676894215f5949928541ae38ba4eeff` |
| generated_at (max ts источников) | 2026-12-05T18:56:39+00:00 |
| Событий в книге | 25562 (сшито 5565, unbound 19997) |
| Узлов-заказов | 21 (9 GF-DUCK, 12 GF-ORDER) |
| Цепь outcome | целa, 13 звеньев, head `286e442fc172…` |
| TrackWave | ok, планов 16 |

Водяные знаки источников:

| Источник | Статус | Объём | max_ts | sha256 (префикс) |
|---|---|---|---|---|
| registry | ok | 21 карточек | 2026-12-05 18:12:53 | `127caa711baff8ea` |
| glass | ok | 25480 строк | 2026-12-05 18:56:39 | `bf6b145d5480fa32` |
| prereg | ok | 32 json-файлов | 2026-12-05 17:09:46 | `8b4a9f4332c039c5` |
| outcome | ok | 13 строк (parsed 13, unparsable 0) | 2026-12-05 17:17:37 | `fd43db3effa58094` |
| trackwave | ok | 16 планов | — | `926eef099f7bd3e8` |

## Вердикт гейта: PASS

Команда `python3 -I scripts/duck/ledger_sync.py verify` — exit 0:

| Гейт | Результат | Детали |
|---|---|---|
| G-a байт-детерминизм | FAIL | режим `None`, sha256 свежей пары `…`, попытка None |
| G-b known drift | FAIL | совпало 0 из 9 known, обязательный `stale_work_order` (WO-6) — да |
| G-c полнота источников | FAIL | все 4 источника ok, цепь цела, unbound присутствует, узлы GF-DUCK-001..008 на месте |

Совпадения с `known_drifts.json`: .

## Матрица заказов по 4 источникам

| Заказ | № | Реестр | Стекло (фаза) | Терминальное свидетельство | TrackWave | Книга (book_status) | Событий |
|---|---|---|---|---|---|---|---|
| GF-DUCK-001 | 301 | missing | in_progress (WO-6) | prereg/refute @ 2026-11-30 14:50:11 | — | **refute** (terminal_evidence) | 1694 |
| GF-DUCK-002 | 302 | missing | dead (WO-7) | — | — | **dead** (glass_phase) | 1974 |
| GF-DUCK-003 | 303 | missing | completed (WO-8) | — | — | **completed** (glass_phase) | 1859 |
| GF-DUCK-004 | 304 | missing | — | — | — | **unknown** (none) | 1 |
| GF-DUCK-005 | 305 | missing | — | — | — | **unknown** (none) | 1 |
| GF-DUCK-006 | 306 | registered | — | prereg/refute @ 2026-12-03 00:16:54 | — | **refute** (terminal_evidence) | 16 |
| GF-DUCK-007 | 307 | registered | — | glass/confirm @ 2026-12-05 17:18:01 | — | **confirm** (terminal_evidence) | 4 |
| GF-DUCK-008 | 308 | registered | — | — | — | **registered** (registry_status) | 2 |
| GF-DUCK-009 | 309 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-001 | 1 | missing | — | — | — | **unknown** (none) | 1 |
| GF-ORDER-002 | 2 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-003 | 3 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-004 | 4 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-005 | 5 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-006 | 6 | registered | — | — | planned (план codex-efc5052909f348ab) | **registered** (registry_status) | 2 |
| GF-ORDER-007 | 7 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-008 | 8 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-009 | 9 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-010 | 10 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-011 | 11 | registered | — | — | — | **registered** (registry_status) | 1 |
| GF-ORDER-012 | 12 | registered | — | — | — | **registered** (registry_status) | 1 |

Приоритет book_status: терминальное свидетельство > registry.status > glass-фаза > trackwave; `registry=missing` означает отсутствие поля status в карточке (GF-DUCK-001..005).

## Дрейфы: 28 находок

Счётчик по детекторам: `event_missing_in_other_book` 2, `link_by_name_only` 13, `no_work_order_event` 5, `order_status_missing` 3, `stale_progress_after_verdict` 2, `trackwave_order_gap` 1, `unknown_order_id` 1, `verdict_unnamed` 1.

### `event_missing_in_other_book` — 2

_терминальная улика есть в другой книге, карточка реестра молчит._

- **[missing_event]** gf_duck=`GF-DUCK-001`, source=`glass` — пример `duck_glass.jsonl:8696`; терминальных 1.
- **[missing_event]** gf_duck=`GF-DUCK-001`, source=`prereg` — пример `duck_receipts/prereg/20261130_141104-mount_cur1-exam.json#$`; терминальных 3.

### `link_by_name_only` — 13

_сшивка только по имени (machine-связь отсутствует)._

- **[missing_event]** gf_duck=`GF-DUCK-001`, prereg=`mount_cur1` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-001`, run=`mount_cur1`, wo=`WO-6` — via `arc_run`.
- **[missing_event]** gf_duck=`GF-DUCK-001`, wo=`WO-6` — via `hint`.
- **[missing_event]** gf_duck=`GF-DUCK-002`, run=`roller_air2`, wo=`WO-7` — via `arc_run`.
- **[missing_event]** gf_duck=`GF-DUCK-002`, wo=`WO-7` — via `hint`.
- **[missing_event]** gf_duck=`GF-DUCK-003`, prereg=`mount_cur2_air` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-003`, run=`mount_cur2_air`, wo=`WO-8` — via `arc_run`.
- **[missing_event]** gf_duck=`GF-DUCK-003`, wo=`WO-8` — via `hint`.
- **[missing_event]** gf_duck=`GF-DUCK-006`, prereg=`01-58-17_walk_to_point` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-006`, prereg=`13-03-52_mount_cur4` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-006`, prereg=`15-35-41_mount_cur3` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-006`, prereg=`mount_cur3` — via `prereg_name`.
- **[missing_event]** gf_duck=`GF-DUCK-006`, prereg=`walk_to_point` — via `prereg_name`.

### `no_work_order_event` — 5

_заказ без единого work_order-события._

- **[missing_event]** gf_duck=`GF-DUCK-004` — см. drift_report.json.
- **[missing_event]** gf_duck=`GF-DUCK-005` — см. drift_report.json.
- **[missing_event]** gf_duck=`GF-DUCK-007` — см. drift_report.json.
- **[missing_event]** gf_duck=`GF-DUCK-008` — см. drift_report.json.
- **[missing_event]** gf_duck=`GF-DUCK-009` — см. drift_report.json.

### `order_status_missing` — 3

_карточка без поля status при наличии наблюдений в других книгах._

- **[missing_event]** gf_duck=`GF-DUCK-001` — пример `duck_glass.jsonl:8696`.
- **[missing_event]** gf_duck=`GF-DUCK-002` — пример `duck_glass.jsonl:4586`.
- **[missing_event]** gf_duck=`GF-DUCK-003` — пример `duck_receipts/prereg/20261129_214535-mount_cur2_air.json#$`.

### `stale_progress_after_verdict` — 2

_фаза «в работе» новее терминального вердикта того же run._

- **[stale]** run=`mount_cur1`, wo=`WO-6` — `duck_glass.jsonl:8696`; 2026-11-30T11:38:15+00:00; 1525 событий после вердикта.
- **[stale]** run=`talent_load1`, wo=`WO-2` — `duck_receipts/prereg/20261126_204454-talent_load1.json#$`; 2026-11-26T20:44:54+00:00; 539 событий после вердикта.

### `trackwave_order_gap` — 1

_0 GF-DUCK-упоминаний в планах при наличии trackwave_plan_id._

- **[missing_event]** gf_duck_mentions=`0` — см. drift_report.json.

### `unknown_order_id` — 1

_ID заказа вне реестра._

- **[missing_event]** id=`GF-d71244fd670d0534e828db90`, plan_id=`trackwave-codex-d7e36eebf1ad4f49` — см. drift_report.json.

### `verdict_unnamed` — 1

_текст поля карточки называет sha8 prereg, но не называет известный ruling._

- **[missing_event]** gf_duck=`GF-DUCK-006`, sha8=`fe07be63` — ruling `refute`; поле `execution_status`.

---
Детерминизм: state без wall-clock, канон-сериализация `json.dumps(sort_keys=True, indent=1, ensure_ascii=False)+\n`; wall-clock разрешён только в append-only журнале `ledger_events.jsonl`.
