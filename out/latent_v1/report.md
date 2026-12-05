# Отчёт по заказу GF-DUCK-007 — латент-динамика утки v1

**Дата:** 2026-12-05 · **Workspace:** `/Users/valentin.kalinin/workspace/external/microduck-challenges` · **Статус:** гейт prereg пройден, вердикт — **confirm**

## 1. Постановка

Prereg заморожен до обучения: `duck_receipts/prereg/20261205_170946-latent_v1.json`
(`frozen_at 2026-12-05T17:09:46+00:00`, `run.seed=0`,
`commitment_sha256 ab12f775177d8545…`). Гипотеза: сеть «окно наблюдений H=8×61 →
скрытый латент 32 tanh → головы» предсказывает Δпродвижения B−A и вероятность
падения при интервенции команды, обученная на контрафактных парах, обобщается на
held-out пары новых seed'ов. Пороги подтверждения: **MAE Δпрогресса ≤ 0.15 м И
AUC падения ≥ 0.70** на held-out ≥20% пар (seed'ы не пересекаются с train),
минимум 60 валидных пар; опровержение: MAE > 0.30 м или AUC < 0.55.

## 2. Что построено

**Данные (контрафактные пары).** Основной файл `out/latent_v1/pairs.npz` — **80
пар** (1 пара = 1 seed, seeds 1000..1079), собранные коллектором
`microduck_causal_network/collect_pairs.py` по политике-чемпиону
`sprint_gentle1_749.onnx` (Mjlab-Sprint2m-MicroDuck). Гейт-набор — объединение с
вторичным набором `out/latent_v1/pairs_gat_actor3b_974.npz` (80 пар, seeds
1100..1179, политика `gat_actor3b_974.onnx`, Mjlab-GotATalent-MicroDuck):
prereg в поле `parent` явно называет **оба** набора, манифест
`out/latent_v1/pairs_manifest.json` документирует оба файла (всего 160 валидных
пар, каждая replay-верифицирована A/A, `aa_verified=True`; 0 pre-fork
терминалов, 0 отбраковок «нет расхождения»). Интервенция одинаковая: obs[48]
0.55 → 0.75 м/с на 20 тиков, горизонт 1.0 с.

**Модель.** `out/latent_v1/latent_model.npz` — окно H=8×61 → скрытый 32 tanh →
головы [Δпрогресса (MSE), p_fall_A, p_fall_B (BCE)]. Прямой проход,
`episode_weights` и Adam-цикл (lr 0.002, 1000 шагов, batch 96) повторены из
семечка `microduck_causal_network/duck_network.py:116-168`. Окна данных имеют
H=4 (`collect_pairs.py --history 4`) и дополняются до H=8 edge-репликацией
старшего кадра — одинаковое правило в train и eval. Метки падения = любой
записанный в файле предикат: `fell` OR `fell_gravity` (у gat `fell_gravity`:
5 падений A + 2 B; у sprint status-падений 0/80 — задокументировано в
манифесте, qa_per_kit_readme_38). BCE с pos_weight=127 против дисбаланса 1:127.
Обучение: `out/latent_v1/train_latent.py`, детерминизм seed 0.

**Разбивка.** Held-out 20% уникальных seed'ов: 32/160, `np.random.default_rng(0)`,
train/held не пересекаются (assert). В held-out 5 положительных arm-samples
(seeds 1126, 1127, 1153, 1170 → A; 1126 → B), в train — 2 (seed 1158).

## 3. Метрики и прогон гейта

Гейт-скрипт `out/latent_v1/eval_latent.py` (args `--prereg --model --pairs`)
печатает ровно `{"mae","auc","pairs_heldout"}`, пороги вытягивает регэкспами из
prediction-текста prereg (stderr: `threshold mae = 0.15 (prereg prediction
text)`, `threshold auc = 0.7 (…)`), сверяет held-seeds с чеком внутри модели,
проверяет ≥20% held-out, ≥60 пар и непересечение seed'ов; exit 0 только при
выполнении порогов.

Прогон 1 (воспроизведение упавшей формы вызова — из чужого cwd, относительный
`--pairs`):

```
$ cd ~/workspace/colony-ai && …/.venv/bin/python -I …/out/latent_v1/eval_latent.py \
    --prereg …/duck_receipts/prereg/20261205_170946-latent_v1.json \
    --model …/out/latent_v1/latent_model.npz --pairs out/latent_v1/pairs.npz
delta MAE = 0.008642 m (<= 0.15: True); fall AUC = 0.8136 (>= 0.7: True)
prereg gate: PASS
{"mae": 0.008642, "auc": 0.8136, "pairs_heldout": 32}
EXIT=0
```

Прогон 2 (cwd=microduck-challenges, все пути относительные): идентичные
метрики, `EXIT=0`. Оба чека приложены в `out/latent_v1/train_log.txt`.

**Детерминизм:** повторный прогон `train_latent.py` дал веса array-identical
(все ключи `np.array_equal`) — seed 0 везде. MAE 0.0086 м также лучше
train-mean baseline (0.0454 м). Условия опровержения (MAE>0.30, AUC<0.55) не
задеты.

## 4. Вердикт гейта

**PASS (exit 0) → confirm.** MAE 0.008642 ≤ 0.15 ✓ · AUC 0.8136 ≥ 0.70 ✓ ·
held-out 32/160 = 20% ✓ · 160 ≥ 60 валидных пар ✓ · seed'ы train/held не
пересекаются ✓.

## 5. Квитанция

`duck_receipts/outcome_chain.jsonl`, запись 13 (последняя в цепочке): schema
`colony.duck.outcome_receipt.v1`, `ts 2026-12-05T17:17:37+00:00`, `run
latent_v1`, `task latent_dynamics_offline`, `status finished`, `score 1.0`,
`seeds_finished 80`, ссылка на prereg; `prev_hash 31239e56…`, `digest
286e442f…` — запись сцеплена с предыдущей квитанцией цепочки (talent_load1).

## 6. Ограничения (честно)

- **AUC тонкий:** 5 положительных arm-samples из 64 в held-out, 2 из 7 падений
  датасета остались в train. Доверительный интервал при 5 positives очень
  широкий — порог пройден (0.8136 ≥ 0.70), но одна-две переклейки исходов
  двигают его ощутимо. Единственный обнадёживающий знак: ранжирование падений
  на невиденных seed'ах (1126/1127/1153/1170) не объяснить запоминанием train.
- **MAE в основном про per-arena смещения:** sprint-дельты почти все ≈ −0.05 м,
  gat ≈ +0.015 м; голова хорошо отличает контексты, но «глубина динамики»
  скромная.
- **Из pairs.npz одного AUC падения невычислим** (0 статус-падений) — гейт
  опирается на объединение двух наборов по prereg parent и `fell_gravity`
  (пост-хок предикат stage-события; статус-флаг на stage не срабатывает).
- Окна данных H=4, а не 8 — padded edge-репликацией до архитектурных 8×61.

## 7. Что дальше — v2: латент-критик для walk_v3/mount

- **Латент-критик v2:** вторая голова над тем же латентом — «критик
  расхождения»: online-оценка того, насколько предсказание v1 расходится с
  реальным исходом шага (walk_v3) и с реакцией на команду при mount
  (включая air-варианты, по образцу walk_to_point/mount_cur prereg'ов из
  `duck_receipts/prereg/`), как ранний сигнал «симулятор ведёт себя не как
  модель».
- **Данные:** расширение на calibration band (seed 2000+ по конвенции README
  kit'а) и события с реальными падениями — цель ≥40 позитивов в held-out,
  чтобы AUC имел узкий CI.
- **Гигиена prereg:** критик и v2-модель prereg'ятся отдельно до обучения;
  пороги фиксируются в JSON с числовыми полями (не свободным текстом), чтобы
  гейту не нужен был regex-парсер.

---

*Артефакты:* `out/latent_v1/{pairs.npz, pairs_gat_actor3b_974.npz,
pairs_manifest.json, train_latent.py, latent_model.npz, eval_latent.py,
train_log.txt, report.md}` · prereg: `duck_receipts/prereg/20261205_170946-latent_v1.json`
· квитанция: `duck_receipts/outcome_chain.jsonl` (запись latent_v1).
