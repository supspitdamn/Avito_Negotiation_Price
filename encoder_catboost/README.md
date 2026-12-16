# RuBERT + CatBoost

Финальная схема:

```text
RuBERT top-5 spans
        ↓
CatBoostRanker выбирает точный фрагмент
        ↓
CatBoostClassifier решает PRICE или NONE
```

На validation этот вариант получил 82,28% macro-F1 против 80,87% у чистого
RuBERT. Полный журнал экспериментов находится в корневом `README.txt`.

## 1. Подготовка RuBERT

```powershell
python rubert_tiny2\prepare_data.py
python rubert_tiny2\train_rubert.py --device cuda --holdout-val --output-dir models/rubert-validation
```

## 2. OOF-кандидаты train

Каждый fold сразу сохраняется, поэтому прерванный прогон можно продолжить:

```powershell
python encoder_catboost\generate_oof_candidates.py `
  --folds 5 --top-k 5 --device cuda --resume
```

Результат: `encoder_catboost/train_oof_candidates.csv`.

## 3. Validation-кандидаты

```powershell
python encoder_catboost\generate_candidates.py `
  --input data\val.csv `
  --output encoder_catboost\val_candidates.csv `
  --run-dir "models\rubert-validation\<папка-прогона>" `
  --top-k 5 --device cuda
```

## 4. Обучение двух CatBoost

Span-ranker:

```powershell
python encoder_catboost\train_oof_ranker.py `
  --train encoder_catboost\train_oof_candidates.csv `
  --val encoder_catboost\val_candidates.csv
```

PRICE/NONE classifier с отдельными порогами по vertical:

```powershell
python encoder_catboost\train_none_classifier.py `
  --train encoder_catboost\train_oof_candidates.csv `
  --val encoder_catboost\val_candidates.csv
```

Модели и пороги:

```text
models/encoder-catboost-ranker.cbm
models/encoder-catboost-none-classifier.cbm
models/encoder-catboost-none-classifier.json
```

## 5. Проверка validation

```powershell
python encoder_catboost\evaluate_full_val.py `
  --candidates encoder_catboost\val_candidates.csv
```

## 6. answer.csv

Для финального предсказания можно обучить RuBERT сразу на `train + val`:

```powershell
python rubert_tiny2\train_rubert.py --device cuda
```

Этот прогон использует `val` при обучении и настройке собственного порога NONE.
Для сравнения ранжировщиков используйте validation-кандидатов от прогона
`--holdout-val`. Генерация OOF по-прежнему использует только фолды `train`.

```powershell
python encoder_catboost\generate_candidates.py `
  --input data\test.csv `
  --output encoder_catboost\test_candidates.csv `
  --top-k 5 --device cuda

python encoder_catboost\predict_hybrid.py
```

`predict_hybrid.py` использует ranker, отдельный PRICE/NONE classifier и
сохранённые vertical-пороги. Чаты без допустимых кандидатов получают `NONE`.
Готовый файл сохраняется в корне как `answer.csv`.

## Эксперимент с mDeBERTa

После подготовки OOF и validation-кандидатов и обучения двух CatBoost-моделей:

```powershell
python encoder_catboost\train_mdeberta_reranker.py --bf16
```

Для запуска нужны PyTorch, `transformers==4.57.3`, SentencePiece, pandas и
CatBoost. Эта версия Transformers читает `spm.model` через SentencePiece
при `use_fast=False`. Флаг `--bf16` рассчитан на совместимую CUDA
видеокарту. По умолчанию обрабатывается одна группа кандидатов за проход,
градиенты накапливаются по восьми группам. Артефакты пишутся в
`models/mdeberta-reranker`. Для повторного прогона укажите новый `--output`.

Скрипт сверяет символьные границы с исходным текстом и обучается на группах,
где есть и правильный, и неправильный фрагмент. На полном validation он
сравнивает CatBoost и mDeBERTa с одинаковым PRICE/NONE, выводит Recall@1 до
отсечения, F1 по вертикалям, macro-F1 и число исправленных и потерянных
точных ответов. Диалоги без кандидатов учитываются как предсказания NONE.
