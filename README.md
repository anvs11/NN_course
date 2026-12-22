# Распознавание рукописных цифр на NumPy

Курсовой проект по многоклассовой классификации изображений рукописных цифр из набора данных MNIST. Нейронная сеть реализована на Python с использованием NumPy и обучается на CPU.

В проекте реализованы все этапы построения нейросети: отдельный нейрон, полносвязные слои, функция активации ReLU, численно устойчивая функция потерь Softmax Cross-Entropy, обратное распространение ошибки и градиентный спуск по мини-батчам.

## Архитектура модели

```text
Изображение 28 × 28 → 784 признака → Dense(H) → ReLU → Dense(10) → 10 логитов
```

Пиксели нормализуются до диапазона [0, 1]. Выходной слой формирует 10 логитов, по максимальному из которых определяется класс цифры (от 0 до 9). В экспериментах сравниваются скрытые слои шириной 32 и 64 нейрона.

## Установка

Требуется Python 3.10 или новее. Единственная внешняя зависимость проекта — NumPy. Все команды выполняются в корне репозитория.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Если PowerShell ограничивает запуск `Activate.ps1`, используйте `.\.venv\Scripts\python.exe` вместо `python` в командах установки и запуска.

### Linux и macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Скачивание MNIST

```bash
python -m mnist_numpy.data
```

Загрузчик скачивает четыре файла MNIST в каталог `data/mnist/` и проверяет их контрольные суммы SHA-256. При необходимости файлы можно скачать вручную с [зеркала MNIST](https://github.com/cvdfoundation/mnist#download) и поместить в этот каталог без распаковки.

Используется фиксированное разбиение с seed 42: 55 000 изображений для обучения, 5 000 для валидации и 10 000 для финального тестирования.

## Проверка реализации

```bash
python -m unittest discover -v
```

Тесты проверяют работу нейрона, полносвязных слоёв, градиентов, функции потерь, модели и обучения. Для выполнения тестов MNIST скачивать не требуется.

## Обучение и воспроизведение экспериментов

Сравнение двух конфигураций проводится при одинаковых параметрах: 10 эпох, размер батча 128, скорость обучения 0.1 и seed 42.

```bash
python train.py --hidden-size 32 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --run-dir runs/width32
python train.py --hidden-size 64 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --run-dir runs/width64
```

Конфигурация с 64 скрытыми нейронами показала лучшую точность на валидационной выборке и была выбрана для финального запуска на MNIST.

```bash
python train.py --hidden-size 64 --epochs 10 --batch-size 128 --learning-rate 0.1 --seed 42 --test --run-dir runs/final
```

Для каждого повторного запуска необходимо указывать новый каталог `--run-dir`. Список доступных параметров можно посмотреть командой `python train.py --help`.

## Результаты

<table>
  <thead>
    <tr>
      <th>Ширина скрытого слоя</th>
      <th>Val accuracy</th>
      <th>Val loss</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>32</td>
      <td>95.18%</td>
      <td>0.1664</td>
    </tr>
    <tr>
      <td>64</td>
      <td><strong>95.96%</strong></td>
      <td><strong>0.1450</strong></td>
    </tr>
  </tbody>
</table>

На полной тестовой выборке выбранная модель достигла **96.24% accuracy** при test loss **0.1287**.

После каждого запуска в указанном каталоге сохраняются файлы:

<table>
  <thead>
    <tr>
      <th>Файл</th>
      <th>Содержимое</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>history.csv</code></td>
      <td>Метрики обучения и валидации по эпохам</td>
    </tr>
    <tr>
      <td><code>metrics.json</code></td>
      <td>Параметры запуска и итоговые метрики</td>
    </tr>
    <tr>
      <td><code>confusion.csv</code></td>
      <td>Матрица ошибок (при запуске с <code>--test</code>)</td>
    </tr>
    <tr>
      <td><code>mistakes.csv</code></td>
      <td>Индексы, истинные и предсказанные классы ошибочно распознанных цифр (при запуске с <code>--test</code>)</td>
    </tr>
  </tbody>
</table>

Чтобы посмотреть конкретное тестовое изображение в терминале, укажите его индекс:

```bash
python -m mnist_numpy.data --split test --index 8
```

Подробное сравнение конфигураций и анализ ошибок приведены в [REPORT.md](REPORT.md).

## Структура проекта

- `mnist_numpy/layers.py` — нейрон, Dense и ReLU.
- `mnist_numpy/loss.py` — Softmax Cross-Entropy и её градиент.
- `mnist_numpy/model.py` — многослойная нейронная сеть.
- `mnist_numpy/training.py` — обучение по мини-батчам.
- `mnist_numpy/data.py` — загрузка и подготовка MNIST.
- `train.py` — запуск экспериментов и сохранение метрик.
- `tests/` — автоматические тесты.
- `requirements.txt` — зависимости проекта.

Исходный учебный репозиторий: [CyberAthlet/NN_course](https://github.com/CyberAthlet/NN_course).
