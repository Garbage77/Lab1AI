# Классификация Stanford Dogs с помощью DenseNet-40

Лабораторная работа № 1, вариант 12. Исследование DenseNet-40 (L = 40, k = 12) при дообучении с весами, предобученными на CIFAR-100, и при обучении с нуля. Для сравнения оптимизаторов используются Adam и Ranger.

## Данные

[Stanford Dogs Dataset](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset) — 20 580 изображений, 120 пород собак.

Перед разбиением из набора удалены точные дубликаты по MD5 (89 файлов), осталось 20 491 изображение. Выборки разделены стратифицированно, с фиксированным `random_state=42`:

| Выборка | Изображений | Доля |
|---|---:|---:|
| Обучающая | 14 343 | 70% |
| Валидационная | 3 074 | 15% |
| Тестовая | 3 074 | 15% |

Разбиение сохранено в `split.csv` (столбцы `path`, `class_name`, `md5`, `label`, `split`), список из 120 классов — в `classes.csv`. Они используются во всех экспериментах. Пересечений между выборками нет, все классы представлены во всех выборках.

Для обучающей выборки применяются `RandomResizedCrop(64, scale=(0.5, 1.0))`, `RandomHorizontalFlip` и `ColorJitter` (яркость, контраст и насыщенность до 0.2). Для валидации и теста — `Resize(73)` и `CenterCrop(64)`. Далее изображения преобразуются в тензоры и нормализуются по среднему и стандартному отклонению CIFAR-100: `MEAN = (0.5071, 0.4865, 0.4409)`, `STD = (0.2673, 0.2564, 0.2762)`.

## Модель и обучение

Используется собственная реализация DenseNet-40 на PyTorch:

- начальная свёртка 3×3 (16 фильтров);
- три плотных блока по 12 слоёв `BatchNorm → ReLU → Conv 3×3`, каждый слой добавляет k = 12 каналов;
- два переходных слоя `BatchNorm → ReLU → Conv 1×1 → AvgPool 2×2` между блоками;
- финальная `BatchNorm → ReLU`, глобальный `AdaptiveAvgPool2d` и `Linear(…, 120)`.

В экспериментах с переносом обучения загружаются веса DenseNet-40, предобученной на CIFAR-100 (`runs/cifar_pretrain/best.pt`), последний слой `Linear(…, 100)` заменяется на `Linear(…, 120)`, все слои сети дообучаются. В третьем эксперименте та же архитектура инициализируется случайными весами.

| Эксперимент | Инициализация | Оптимизатор | Learning rate | Эпох |
|---|---|---|---:|---:|
| `pre_adam` | CIFAR-100 | Adam | 0.001 | 30 |
| `pre_ranger` | CIFAR-100 | Ranger | 0.001 | 30 |
| `scratch_adam` | Случайная | Adam | 0.001 | 30 |

Общие настройки:

- Размер входа — 64 × 64; batch size — 64.
- Функция потерь — `CrossEntropyLoss`.
- `weight_decay=0.0001`, планировщик `CosineAnnealingLR` (`T_max=30`).
- Смешанная точность (AMP, float16) при обучении на CUDA.
- Лучшая модель сохраняется по Accuracy на валидационной выборке (`best.pt`); на тесте модель оценивается один раз после обучения.
- После каждой эпохи сохраняются `last.pt` (чтобы продолжить обучение после обрыва) и `history.json`.

Эксперименты проводились на Kaggle с GPU NVIDIA Tesla T4, PyTorch 2.11.0 (CUDA 13.0). Ranger взят из библиотеки `pytorch_optimizer`.

## Результаты

Метрики рассчитаны на тестовой выборке из 3 074 изображений. Для Precision и Recall приведено усреднение `macro` (метрика считается для каждой породы отдельно, затем берётся среднее по 120 породам) и `weighted` (с весами по числу изображений в классе).

| Модель | Accuracy | Precision macro | Recall macro | Precision weighted | Recall weighted |
|---|---:|---:|---:|---:|---:|
| DenseNet-40 + Adam (pretrained) | **49.93%** | **0.4968** | **0.4947** | **0.4981** | **0.4993** |
| DenseNet-40 + Ranger (pretrained) | 43.88% | 0.4343 | 0.4321 | 0.4380 | 0.4388 |
| DenseNet-40 + Adam (scratch) | 35.91% | 0.3445 | 0.3524 | 0.3467 | 0.3591 |

Показатели обучения:

| Модель | Лучшая эпоха | Лучшая val Accuracy | Мин. val loss | Train acc (30-я эпоха) | Val acc (30-я эпоха) | Время, мин |
|---|---:|---:|---:|---:|---:|---:|
| pretrained + Adam | 29 | 51.17% | 1.779 | 62.72% | 50.68% | 35.2 |
| pretrained + Ranger | 29 | 46.81% | 2.005 | 55.70% | 46.62% | 33.4 |
| scratch + Adam | 30 | 36.89% | 2.417 | 41.01% | 36.89% | 33.4 |

В данном эксперименте лучший результат показала предобученная DenseNet-40 с Adam. По тестовой Accuracy она опередила Ranger на 6.05 процентного пункта, а модель без предобучения — на 14.02 п. п. Эти результаты относятся к выбранному разбиению данных и параметрам обучения: в частности, при одинаковом `lr=0.001` и бюджете в 30 эпох Ranger не успел сойтись так же глубоко, как Adam (у него при этом меньше разрыв между train и val Accuracy).

Точность около 50% объясняется компактностью DenseNet-40 (архитектура рассчитана на изображения 32 × 32) и сжатием снимков до 64 × 64, при котором теряются мелкие детали шерсти и морды. Основные ошибки приходятся на визуально близкие породы: Siberian husky и malamute, standard schnauzer и miniature schnauzer, Walker hound и English foxhound.

### Графики обучения

![Accuracy](results/accuracy.png)

![Loss](results/loss.png)

Дополнительно: разрыв train − val, learning rate и время эпохи, а также сравнение моделей по лучшей val Accuracy, test Accuracy и отношению train/val Accuracy на 30-й эпохе.

![Все кривые обучения](results/curves.png)

![Сравнение моделей](results/comparison.png)

### Матрицы ошибок

Строки — истинный класс, столбцы — предсказанный, значения нормированы по строкам.

| pretrained + Adam | pretrained + Ranger | scratch + Adam |
|---|---|---|
| ![](results/cm_pre_adam.png) | ![](results/cm_pre_ranger.png) | ![](results/cm_scratch_adam.png) |

### Самые трудные породы

| pretrained + Adam | pretrained + Ranger | scratch + Adam |
|---|---|---|
| ![](results/worst_pre_adam.png) | ![](results/worst_pre_ranger.png) | ![](results/worst_scratch_adam.png) |

### Примеры классификации

Примеры верных (верхний ряд) и ошибочных (нижний ряд) предсказаний модели `pre_adam`:

![Примеры](results/examples.png)

## Структура репозитория

```text
.
├── nootebook_lab1.ipynb   # код: данные, модель, обучение, оценка, графики
├── split.csv              # стратифицированное разбиение 70/15/15
├── classes.csv            # список из 120 классов (порядок = индексы меток)
├── requirements.txt       # зависимости
├── results/               # графики, примеры, метрики
├── reports/               # отчёт по лабораторной работе
└── README.md
```

В ноутбуке дополнительно сохраняются (в `results/` на Kaggle) предсказания по каждому тестовому изображению (`predictions_*.csv`), матрицы ошибок (`cm_*.csv`, `cm_*.npy`), точность по породам (`per_class_acc_*.csv`), топ-50 путаниц (`top_confusions_*.csv`), истории обучения (`history_*.json`) и `config.json` с гиперпараметрами.

## Запуск

Эксперименты выполнялись в ноутбуке на Kaggle. Для повторения:

1. Создать новый ноутбук Kaggle и загрузить `nootebook_lab1.ipynb`.
2. В настройках выбрать **Accelerator → GPU (T4 / P100)** и включить **Internet → On** (нужен для `pip install pytorch_optimizer`).
3. Через **Add Input** добавить датасет [`jessicali9530/stanford-dogs-dataset`](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset).
4. Через **Add Input** добавить датасет [`nikolayshamotaylov/dogs-lab`](https://www.kaggle.com/datasets/nikolayshamotaylov/dogs-lab): в нём лежат `split.csv`, `classes.csv` и предобученные на CIFAR-100 веса (`runs/cifar_pretrain/best.pt`). Cистема находит их автоматически.
5. Выполнить ячейки ноутбука по порядку.

Если `split.csv` и `classes.csv` не найдены, ноутбук сам построит разбиение 70/15/15 с `random_state=42`. Если для эксперимента уже есть `last.pt`, обучение продолжится с последней сохранённой эпохи.

### Локальный запуск

Нужен Python 3.12. Установите PyTorch под своё устройство (для NVIDIA GPU — сборку с нужной версией CUDA, см. [pytorch.org](https://pytorch.org/get-started/locally/)), затем остальные зависимости:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

В ячейках ноутбука нужно заменить пути `/kaggle/input` и `/kaggle/working` на локальные.

## Источники

- [Stanford Dogs Dataset (Kaggle)](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset)
- [Novel Dataset for Fine-Grained Image Categorization (Khosla et al., 2011)](https://people.csail.mit.edu/khosla/papers/fgvc2011.pdf)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [On the Variance of the Adaptive Learning Rate and Beyond (RAdam)](https://arxiv.org/abs/1908.03265)
- [pytorch-optimizer (Ranger)](https://github.com/kozistr/pytorch_optimizer)
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/)
