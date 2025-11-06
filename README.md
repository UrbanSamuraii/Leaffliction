# Leaffliction

Image classification project for detecting leaf diseases using PyTorch (ResNet-18).
42 School project.

<details>
<summary>🇬🇧 ENGLISH VERSION</summary>

## Installation
```bash
make install
source ~/.bashrc
make data
```
These commands will create a virtual environment `(.venv)`, 
install all dependencies from `requirements.txt`, and prepare the dataset.

## Configuration
Global settings live in the root `config.yaml` (paths, training loop, dataloader
defaults, matmul precision). You can point to another file with the
`LEAFFLICTION_CONFIG` environment variable, while `BATCH_SIZE` and
`NUM_WORKERS` still override the configured values for quick experiments.


## Code style check
```bash
norminette_python --version
```
## Check `norminette_python`
```bash
norminette_python
```
or
```bash
make lint-check 
```

## GPU check
```bash
./gpu_check.py
```

<br>

## Run the readme
```bash
make start
```

## To enter the (.venv):
```bash
source .venv/bin/activate
```
```bash
cd srcs
```

<br>

## Test each module
### Distribution
```bash
./Distribution.py ./Apple
./Distribution.py ./Apple --save ./data/out_charts
./Distribution.py ./Grape
./Distribution.py ./augmented_directory
```
Checks dataset `distribution` by classes and saves histograms.

### Augmentation
```bash
./Augmentation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Augmentation.py ./Apple
./Augmentation.py ./Grape
```
Tests geometric and photometric `augmentations`.

### Transformation
```bash
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG --no-show

./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --h
./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --no-show
```
Runs `PlantCV-based` `transformations` (blur, mask, ROI, pseudolandmarks, histogram).

### train
```bash
./train.py ./Apple/
./train.py ./Grape/
```
`Trains` a ResNet-18 model on dataset and saves the checkpoint.

### predict
```bash
./predict.py ./Apple/apple_healthy/image\ \(1\).JPG
```
Loads the `trained` model and predicts the class of the image.

## Exit the (.venv)
```bash
deactivate
```
---
<br>

## Model architecture
`ResNet-18` is divided into:
- Feature extractor — extracts 512 features from the image.
- Fully connected classifier — outputs class probabilities.

<br>

# leaffliction lib
## Key libraries (requirements.txt).
`torch`, `torchvision` – PyTorch and pre-trained models
`numpy`, `pillow`, `matplotlib` – image & math utilities
`scikit-image`, `opencv-python-headless` – image transformations
`albumentations`, `plantcv`, `rembg` – image analysis & augmentation
`scikit-learn`, `tqdm`, `rich` – metrics, progress bars, colored logs
`streamlit` – interactive interface (optional demo)

</details>

---

<details> <summary>🇫🇷 VERSION FRANÇAISE</summary>

## Installation
```bash
make install
source ~/.bashrc
make data
```
Ces commandes créent l’environnement virtuel `(.venv)`, 
installent (`requirements.txt`) les dépendances et préparent le dataset.

<br>

## Code style check
```bash
norminette_python --version
```
## check `norminette_python`
```bash
norminette_python
```
or
```bash
make lint-check 
```

<br>

## Lancer le readme
```bash
make start
```

## To enter the (.venv):
```bash
source .venv/bin/activate
cd srcs
```

<br>

## Tester chaque module
### Distribution
```bash
./Distribution.py ./Apple
./Distribution.py ./Apple --save ./data/out_charts
./Distribution.py ./Grape
./Distribution.py ./augmented_directory
```
Analyse la `distribution` du dataset et enregistre les graphiques.

### Augmentation
```bash
./Augmentation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Augmentation.py ./Apple
./Augmentation.py ./Grape
```
Teste les `augmentations` géométriques et photométriques.

### Transformation
```bash
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG --no-show

./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --h
./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --no-show
```
Applique des `transformations` `PlantCV` (flou, masques, ROI, histogramme…).

### train
```bash
./train.py ./Apple/
./train.py ./Grape/
```
`Entraîne` le modèle `ResNet-18` sur dataset.

### predict
```bash
./predict.py ./Apple/apple_healthy/image\ \(1\).JPG
```
Charge le modèle et `prédit` la classe de la feuille.

## Quitter (.venv)
```bash
deactivate
```
---
<br>

## Architecture du modèle
`ResNet-18` se compose de deux blocs :
- Extracteur de caractéristiques (512 features)
- Classificateur fully-connected

<br>

# leaffliction lib
## Bibliothèques principales (requirements.txt).
`torch`, `torchvision` – apprentissage profond
`numpy`, `pillow`, `matplotlib` – outils math & image
`scikit-image`, `opencv-python-headless` – transformations d’images
`albumentations`, `plantcv`, `rembg` – analyse & augmentation
`scikit-learn`, `tqdm`, `rich` – métriques, barres de progression
`streamlit` – interface web interactive (optionnel)

</details>

---

<details>
<summary>🇷🇺 RUSSIAN VERSION</summary>

## Установка
```bash
make install
source ~/.bashrc
make data
```
Эти команды создадут виртуальное окружение `(.venv)`, 
установят (`requirements.txt`) все зависимости и подготовят датасет.

<br>

## Code style check
```bash
norminette_python --version
```
## Проверить `norminette_python`
```bash
norminette_python
```
or
```bash
make lint-check 
```

<br>

## Запустить readme
```bash
make start
```

## To enter the (.venv):
```bash
source .venv/bin/activate
cd srcs
```

<br>

## Tester chaque module
### Distribution
```bash
./Distribution.py ./Apple
./Distribution.py ./Apple --save ./data/out_charts
./Distribution.py ./Grape
./Distribution.py ./augmented_directory
```
Проверяет `распределение` изображений по классам и строит графики.

### Augmentation
```bash
./Augmentation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Augmentation.py ./Apple
./Augmentation.py ./Grape
```
Тестирует генератор `аугментаций` (повороты, сдвиги, искажения и т.п.).

### Transformation
```bash
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Transformation.py ./Apple/apple_healthy/image\ \(1\).JPG --no-show

./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --h
./Transformation.py -src Apple/apple_healthy/ -dst dst_directory --no-show
```
Проверяет корректность работы `PlantCV` и создание изображений после фильтрации и анализа.

### train
```bash
./train.py ./Apple/
./train.py ./Grape/
```
Обучает модель `ResNet-18` и сохраняет чекпоинт `(.pth)`.

### predict
```bash
./predict.py ./Apple/apple_healthy/image\ \(1\).JPG
```
Проверяет работу инференса и `предсказывавет` вывод класса листа.

## Выйти (.venv)
```bash
deactivate
```
---
<br>

## Архитектура ResNet-18
`ResNet-18` состоит из двух частей:
- Извлечение признаков (feature extractor) — 512 признаков;
- Полносвязный классификатор (FC) — определяет класс болезни.

<br>

# leaffliction lib
## Все библиотеки используемые в requirements.txt
- `torch`           основная библиотека обучения нейросетей
- `torchvision`     готовые архитектуры (resnet18), аугментации, загрузка изображений

- `numpy`           математика, работа с массивами (везде: обработка изображений, метрики, статистика)
- `pillow`          открытие/сохранение изображений (PIL)
- `matplotlib`      построение графиков, визуализация распределений (Distribution.py)

- `scikit-image`    фильтры, повороты, морфология, ресайзы (для Transformation.py)
- `opencv-python-headless`    обработка изображений, resize/blur/affine без GUI; вариант «headless», т.е. без X11-зависимостей

- `albumentations`  библиотека продвинутых аугментаций изображений (Elastic, GridDistortion, ShiftScaleRotate и др.)
- `plantcv`         пакет программного обеспечения для анализа изображений с открытым исходным кодом, специально разработанный для растениеводства.
- `rembg`           инструмент для удаления фона изображений

- `streamlit`       интерактивный веб-интерфейс для визуализации и тестирования (например, превью аугментаций или предсказаний модели)
- `tqdm`            красивые прогресс-бары при циклах
- `rich`            цветной вывод в консоли и таблицы

- `scikit-learn`    метрики, разбиение train/test, confusion matrix и т.п.

- `click`           библиотека для удобных CLI-интерфейсов (python script.py --arg value)
- `pyyaml`          чтение/запись YAML-конфигов (например, настройки augmentations)
- `--extra-index-url https://download.pytorch.org/whl/cpu`    говорит pip, где искать колёса PyTorch для CPU
- `opencv-python-headless`    обработка изображений и геометрические преобразования без GUI-зависимостей

</details>
