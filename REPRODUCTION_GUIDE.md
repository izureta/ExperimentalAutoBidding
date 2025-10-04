# 🔬 Руководство по воспроизведению результатов

Это руководство показывает, как воспроизвести все результаты анализа BiCB алгоритма: графики кумулятивных трат, симуляцию BiCB и сравнение с оригинальным датасетом.

---

## 📋 Содержание

1. [Подготовка окружения](#1-подготовка-окружения)
2. [Анализ оригинальных трат](#2-анализ-оригинальных-трат)
3. [Симуляция BiCB алгоритма](#3-симуляция-bicb-алгоритма)
4. [Сравнение результатов](#4-сравнение-результатов)
5. [Структура выходных файлов](#5-структура-выходных-файлов)

---

## 1. Подготовка окружения

### 1.1. Установка зависимостей

Следуйте инструкциям из основного [README.md](README.md):

```bash
# Создать conda окружение
conda create -n bicb python=3.8
conda activate bicb

# Установить зависимости
pip install -r requirements.txt

# Установить дополнительную библиотеку для визуализации
pip install matplotlib
```

### 1.2. Подготовка данных

```bash
# Распаковать данные
cd data
unzip bidding_period_0-5.zip
cd ..

# Распаковать модель
cd saved_model/bicb_model/
unzip bicb_model.zip
cd ../..
```

Проверьте, что у вас есть:
- `data/bidding_period_0.csv` ... `data/bidding_period_5.csv`
- `saved_model/bicb_model/clk_model.txt`
- `saved_model/bicb_model/cost_model.txt`

---

## 2. Анализ оригинальных трат

### 2.1. График для одного рекламодателя

Построение графика кумулятивных трат из оригинального датасета:

```bash
conda activate bicb
python plot_cumulative_cost.py --advertiser 1 --period 0
```

**Параметры:**
- `-a, --advertiser` - ID рекламодателя (0-39)
- `-p, --period` - номер периода/дня (0-5)
- `-w, --window` - размер временного окна для агрегации (по умолчанию: 60)

**Примеры:**

```bash
# Рекламодатель 0, период 0
python plot_cumulative_cost.py -a 0 -p 0

# Рекламодатель 5, период 2 с большим окном
python plot_cumulative_cost.py -a 5 -p 2 -w 120

# Посмотреть список доступных рекламодателей
python plot_cumulative_cost.py --list -p 0
```

**Выходные файлы:**
- `advertiser_{ID}_period_{P}_cumulative_cost.png` - график
- `advertiser_{ID}_period_{P}_cumulative_cost.csv` - данные

### 2.2. Массовая генерация графиков

Для создания графиков для нескольких рекламодателей за все периоды:

```bash
# Рекламодатели 0 и 1 за все периоды 0-5
for adv in 0 1; do 
    for period in 0 1 2 3 4 5; do 
        python plot_cumulative_cost.py -a $adv -p $period
    done
done
```

---

## 3. Симуляция BiCB алгоритма

### 3.1. Тестовый запуск (dry-run)

Перед полной симуляцией рекомендуется запустить тестовый режим:

```bash
conda activate bicb
python run_bicb_simulation.py --advertiser 1 --period 0 --dry-run
```

Это обработает только первые 3 временных шага и покажет, что всё работает корректно.

**Ожидаемый вывод:**
```
======================================================================
Симуляция BiCB для рекламодателя 1, период 0
РЕЖИМ: DRY-RUN (только первые 3 шага)
======================================================================
...
✅ Результаты сохранены в: bicb_advertiser_1_period_0_results.csv
   Строк: 3
```

### 3.2. Полная симуляция

#### Вариант A: Запуск в терминале (с выводом)

```bash
conda activate bicb
python run_bicb_simulation.py --advertiser 1 --period 0
```

⚠️ **Внимание:** Полная симуляция занимает **1-2 часа** (900 временных шагов).

#### Вариант B: Запуск в фоне (рекомендуется)

```bash
# Запуск в фоне с логированием
./start_simulation.sh > bicb_simulation.log 2>&1 &

# Проверка статуса
./check_status.sh

# Просмотр лога в реальном времени
tail -f bicb_simulation.log
```

**Скрипт `start_simulation.sh` содержит:**
```bash
#!/bin/bash
cd /Users/iliakruchinin/code-repositories/BiCB
eval "$(/opt/homebrew/Caskroom/miniforge/base/bin/conda shell.bash hook)"
conda activate bicb
exec python -u run_bicb_simulation.py -a 1 -p 0
```

### 3.3. Мониторинг выполнения

Используйте скрипт проверки статуса:

```bash
./check_status.sh
```

**Пример вывода:**
```
==========================================
Статус симуляции BiCB
==========================================
✅ Процесс работает:
   PID: 3378 CPU: 398.1% MEM: 4.4% TIME: 2:05.42

📄 Лог (последние 15 строк):
----------------------------------------
Шаг 850/900: time_step=1389, бюджет=50.23
  → траты=2.34, клики=1, показы=8
...
----------------------------------------

⏳ Результат ещё не готов
==========================================
```

### 3.4. Выходные файлы

После завершения симуляции будут созданы:

- `bicb_advertiser_{ID}_period_{P}_results.csv` - результаты симуляции
- `bicb_simulation.log` - лог выполнения

**Формат CSV файла:**
```csv
time_step,step_cost,clicks,impressions,reward,remaining_budget,cumulative_cost,cumulative_clicks
540,0.0,0.0,0,0.0,300.0,0.0,0.0
541,5.97,2.413,14,167.06,294.03,5.97,2.413
...
```

---

## 4. Сравнение результатов

### 4.1. Построение сравнительных графиков

После завершения симуляции BiCB можно построить сравнительные графики:

```bash
conda activate bicb
python compare_bicb_vs_original.py --advertiser 1 --period 0
```

**Параметры:**
- `-a, --advertiser` - ID рекламодателя
- `-p, --period` - номер периода

### 4.2. Интерпретация результатов

Скрипт выводит сводную статистику:

```
======================================================================
СВОДНАЯ СТАТИСТИКА:
======================================================================
Бюджет: 300.00
CPC границы: [0.1000, 1.2600]

Метрика                               Оригинал            BiCB         Разница
----------------------------------------------------------------------
Всего потрачено                          49.45          299.94         +250.49
Использовано бюджета (%)                 16.48           99.98          +83.50
Кликов                                      30             266            +236
Средний CPC                             1.6483          1.1291         -0.5192
Конверсионный Value                    3425.97        18228.04       +14802.07
ROI (Value/Cost)                       69.2815         60.7717         -8.5097
======================================================================
```

**Ключевые метрики:**

1. **Всего потрачено** - общие затраты за период
2. **Использовано бюджета (%)** - процент использования бюджета
3. **Кликов** - количество полученных кликов
4. **Средний CPC** - средняя стоимость за клик
5. **Конверсионный Value** - `Σ(p_value × is_click)` - суммарная ценность кликов
6. **ROI (Value/Cost)** - отношение ценности к затратам

### 4.3. Выходные файлы

- `comparison_advertiser_{ID}_period_{P}.png` - график с 3 панелями:
  - Кумулятивные траты (Оригинал vs BiCB)
  - Кумулятивный конверсионный Value
  - Кумулятивные клики
  
- `comparison_advertiser_{ID}_period_{P}.csv` - детальные данные сравнения

**Формат CSV:**
```csv
time_step,cumulative_cost_original,cumulative_clicks_original,cumulative_reward_original,
         cumulative_cost_bicb,cumulative_clicks_bicb,cumulative_reward_bicb,
         cost_difference,clicks_difference,reward_difference
540,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
541,0.22,0.083,34.92,5.97,2.413,167.06,-5.75,2.33,132.14
...
```

---

## 5. Структура выходных файлов

### 5.1. Дерево файлов после выполнения всех шагов

```
BiCB/
├── data/
│   ├── bidding_period_0.csv ... bidding_period_5.csv
│   └── raw_data.pickle
├── saved_model/
│   └── bicb_model/
│       ├── clk_model.txt
│       └── cost_model.txt
├── plot_cumulative_cost.py          # Скрипт анализа оригинальных трат
├── run_bicb_simulation.py           # Скрипт симуляции BiCB
├── compare_bicb_vs_original.py      # Скрипт сравнения
├── start_simulation.sh              # Запуск симуляции в фоне
├── check_status.sh                  # Проверка статуса
│
├── Output files (примеры):
├── advertiser_1_period_0_cumulative_cost.png
├── advertiser_1_period_0_cumulative_cost.csv
├── bicb_advertiser_1_period_0_results.csv
├── bicb_simulation.log
├── comparison_advertiser_1_period_0.png
└── comparison_advertiser_1_period_0.csv
```

### 5.2. Описание скриптов

| Скрипт | Назначение | Время выполнения |
|--------|-----------|------------------|
| `plot_cumulative_cost.py` | Анализ оригинальных трат | ~5 сек |
| `run_bicb_simulation.py` | Симуляция BiCB (full) | ~1-2 часа |
| `run_bicb_simulation.py --dry-run` | Тест симуляции | ~30 сек |
| `compare_bicb_vs_original.py` | Сравнение результатов | ~10 сек |
| `check_status.sh` | Проверка статуса симуляции | ~1 сек |

---

## 6. Примеры полного воспроизведения

### 6.1. Минимальный пример (для быстрой проверки)

```bash
# 1. Активировать окружение
conda activate bicb

# 2. Тест симуляции
python run_bicb_simulation.py -a 1 -p 0 --dry-run

# 3. Анализ оригинальных трат
python plot_cumulative_cost.py -a 1 -p 0

# Ожидаемые файлы:
# - bicb_advertiser_1_period_0_results.csv (3 строки)
# - advertiser_1_period_0_cumulative_cost.png
# - advertiser_1_period_0_cumulative_cost.csv
```

### 6.2. Полное воспроизведение для одного рекламодателя

```bash
# 1. Активировать окружение
conda activate bicb

# 2. Анализ оригинальных трат
python plot_cumulative_cost.py -a 1 -p 0

# 3. Запуск полной симуляции BiCB (1-2 часа)
./start_simulation.sh > bicb_simulation.log 2>&1 &

# 4. Мониторинг (в другом терминале)
watch -n 30 ./check_status.sh

# 5. После завершения - сравнение
python compare_bicb_vs_original.py -a 1 -p 0

# Ожидаемые файлы:
# - advertiser_1_period_0_cumulative_cost.png/csv
# - bicb_advertiser_1_period_0_results.csv (901 строка)
# - bicb_simulation.log
# - comparison_advertiser_1_period_0.png/csv
```

### 6.3. Воспроизведение для нескольких рекламодателей

```bash
conda activate bicb

# Массовая генерация оригинальных графиков
for adv in 0 1 2; do
    for period in 0 1 2; do
        python plot_cumulative_cost.py -a $adv -p $period
    done
done

# Для симуляций BiCB запускайте последовательно:
# (каждая занимает 1-2 часа)
python run_bicb_simulation.py -a 0 -p 0
python run_bicb_simulation.py -a 1 -p 0
python run_bicb_simulation.py -a 2 -p 0

# Затем сравнение для каждого
for adv in 0 1 2; do
    python compare_bicb_vs_original.py -a $adv -p 0
done
```

---

## 7. Устранение проблем

### Проблема: симуляция не запускается

**Решение:**
```bash
# Проверьте окружение
conda activate bicb
which python

# Проверьте зависимости
pip list | grep -E "lightgbm|pandas|numpy|matplotlib"

# Пересоздайте окружение при необходимости
conda deactivate
conda env remove -n bicb
conda create -n bicb python=3.8
conda activate bicb
pip install -r requirements.txt
pip install matplotlib
```

### Проблема: лог не пишется

**Решение:**
```bash
# Используйте start_simulation.sh вместо прямого запуска
chmod +x start_simulation.sh
./start_simulation.sh > bicb_simulation.log 2>&1 &

# Проверьте, что процесс запущен
ps aux | grep run_bicb_simulation
```

### Проблема: симуляция слишком долгая

**Причины:**
- Нормальное поведение: 900 временных шагов × 4-5 сек/шаг = 1-2 часа
- На каждом шаге BiCB оптимизирует параметры (p, qu, ql)
- Используется модель LightGBM для предсказаний

**Ускорение невозможно без изменения алгоритма.**

### Проблема: файл не найден при сравнении

**Решение:**
```bash
# Убедитесь, что симуляция завершена
ls -lh bicb_advertiser_1_period_0_results.csv
wc -l bicb_advertiser_1_period_0_results.csv
# Должно быть 901 строка (900 шагов + заголовок)

# Проверьте, что процесс завершился
ps aux | grep run_bicb_simulation
```

---

## 8. Дополнительная информация

### 8.1. Параметры алгоритма BiCB

Из датасета для каждого рекламодателя:
- **budget** - доступный бюджет
- **cpc_upper** - верхняя граница CPC (ограничение на качество траффика)
- **cpc_lower** - нижняя граница CPC (минимальное качество)
- **max_time_step_index** - максимальный временной шаг (обычно 1439)

### 8.2. Как работает симуляция

1. **Загрузка данных**: читает оригинальный датасет с p_value, pctr, least_winning_cost
2. **Инициализация агента**: создает BiCB стратегию с параметрами из датасета
3. **Симуляция по шагам**:
   - BiCB вычисляет оптимальные параметры (p, qu, ql)
   - Вычисляет ставки для всех impression opportunities
   - Симулирует аукцион (выигрыш если bid >= least_winning_cost)
   - Обновляет бюджет и историю
4. **Сохранение результатов**: записывает траты, клики, reward по каждому шагу

### 8.3. Формула конверсионного Value

```
Value = Σ(p_value × фактический_клик)
```

Где:
- **p_value** - предсказанная ценность траффика для рекламодателя
- **фактический_клик** - бинарное значение (1 если клик произошел, 0 иначе)

### 8.4. Результаты для рекламодателя 1, период 0

| Метрика | Оригинал | BiCB | Улучшение |
|---------|----------|------|-----------|
| Потрачено | 49.45 (16%) | 299.94 (100%) | +250.49 |
| Кликов | 30 | 266 | +787% |
| Средний CPC | 1.65 | 1.13 | -31% |
| Конверсионный Value | 3,426 | 18,228 | +432% |
| ROI | 69.28 | 60.77 | -12% |

**Вывод:** BiCB использует весь бюджет эффективнее, получая в 5.3 раза больше Value при снижении среднего CPC.

---

## 9. Контакты и поддержка

Для вопросов и проблем:
- Основной репозиторий: [https://github.com/alimama-tech/BiCB](https://github.com/alimama-tech/BiCB)
- Paper: "Lightweight Auto-bidding based on Traffic Prediction in Live Advertising" (KDD 2025)

---

## 10. Лицензия

Apache License 2.0 - см. файл [LICENSE](LICENSE)
