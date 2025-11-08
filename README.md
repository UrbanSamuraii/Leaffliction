<img title="42_leaffliction" alt="42_leaffliction" src="./subject/banner.png" width="100%">

|           Grade          |                           |
|:------------------------:|:-------------------------:|
| ![](./subject/grade.png) | ![](./subject/detail.png) |
	

<br>

---

<details>
<summary>🇬🇧 ENGLISH VERSION</summary>

## Preamble
Computer vision <a href="./subject/Leaffliction.en.subject.pdf">projet</a> for detecting and classifying plant leaf diseases using image processing and machine learning (ResNet-18).

## Summary
Designed and implemented a complete image analysis pipeline:
- `Distribution`: dataset exploration, visualization (pie & bar charts), automated class statistics.
- `Augmentation`: balanced data generation with advanced geometric & color transformations.
- `Transformation`: feature extraction using PlantCV (Gaussian blur, ROI masking, object analysis, color histograms).
- `Classification`: training a convolutional neural network (ResNet-18) for leaf disease recognition with >90% validation accuracy.

---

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

## leaffliction lib
### Key libraries (requirements.txt).
- `torch`, `torchvision` – PyTorch and pre-trained models
- `numpy`, `pillow`, `matplotlib` – image & math utilities
- `scikit-image`, `opencv-python-headless` – image transformations
- `albumentations`, `plantcv`, `rembg` – image analysis & augmentation
- `scikit-learn`, `tqdm`, `rich` – metrics, progress bars, colored logs
- `streamlit` – interactive interface (optional demo)

</details>

---

<details> <summary>🇫🇷 VERSION FRANÇAISE</summary>

## Préambule
<a href="./subject/Leaffliction.en.subject.pdf">Projet</a> de vision par ordinateur pour la détection et la classification des maladies des feuilles de plantes à l’aide du traitement d’image et de l’apprentissage automatique (ResNet-18).

## Résumé
Conception et mise en œuvre d’un pipeline complet d’analyse d’images :
- `Distribution` : exploration du jeu de données, visualisation (diagrammes circulaires et histogrammes), statistiques automatisées des classes.
- `Augmentation` : génération équilibrée de données avec des transformations géométriques et colorimétriques avancées.
- `Transformation` : extraction de caractéristiques à l’aide de PlantCV (flou gaussien, masquage ROI, analyse d’objets, histogrammes de couleurs).
- `Classification` : entraînement d’un réseau de neurones convolutif (ResNet-18) pour la reconnaissance des maladies des feuilles, avec une précision de validation supérieure à 90 %.

---

## Installation
```bash
make install
source ~/.bashrc
make data
```
Ces commandes créent l’environnement virtuel `(.venv)`, 
installent (`requirements.txt`) les dépendances et préparent le dataset.

## Configuration
Les paramètres globaux se trouvent dans le fichier racine `config.yaml`  
(chemins, boucle d’entraînement, paramètres par défaut du dataloader,  
précision des multiplications matricielles).  
Vous pouvez indiquer un autre fichier via la variable d’environnement  
`LEAFFLICTION_CONFIG`, tandis que `BATCH_SIZE`  
et `NUM_WORKERS` continuent de  remplacer les valeurs configurées pour des expérimentations rapides.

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

## leaffliction lib
### Bibliothèques principales (requirements.txt).
- `torch`, `torchvision` – apprentissage profond
- `numpy`, `pillow`, `matplotlib` – outils math & image
- `scikit-image`, `opencv-python-headless` – transformations d’images
- `albumentations`, `plantcv`, `rembg` – analyse & augmentation
- `scikit-learn`, `tqdm`, `rich` – métriques, barres de progression
- `streamlit` – interface web interactive (optionnel)

</details>

---

<details>
<summary>🇷🇺 RUSSIAN VERSION</summary>

## Преамбула
<a href="./subject/Leaffliction.en.subject.pdf">Проект</a> по компьютерному зрению для обнаружения и классификации заболеваний листьев растений с использованием обработки изображений и машинного обучения (ResNet-18).

## Краткое описание
Разработан и реализован полный конвейер анализа изображений:
- `Distribution`: исследование датасета, визуализация (круговые и столбчатые диаграммы), автоматическая статистика по классам.
- `Augmentation`: балансировка данных с помощью продвинутых геометрических и цветовых трансформаций.
- `Transformation`: извлечение признаков с помощью PlantCV (гауссово размытие, маскирование ROI, анализ объектов, цветовые гистограммы).
- `Classification`: обучение сверточной нейронной сети (ResNet-18) для распознавания заболеваний листьев с точностью валидации более 90 %.

---

## Установка
```bash
make install
source ~/.bashrc
make data
```
Эти команды создадут виртуальное окружение `(.venv)`,   
установят (`requirements.txt`) все зависимости и подготовят датасет.  

## Конфигурация
Глобальные настройки находятся в корневом файле `config.yaml`  
(пути, параметры цикла обучения, значения по умолчанию для загрузчика данных,  
точность матричных операций).  
Вы можете указать другой файл через переменную окружения `LEAFFLICTION_CONFIG`,  
а переменные `BATCH_SIZE` и `NUM_WORKERS` всё так же переопределяют значения из конфигурации для быстрых экспериментов.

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

## leaffliction lib
### Все библиотеки используемые в requirements.txt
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

---

<br>

# Leaffliction
Image classification project for detecting leaf diseases using PyTorch (ResNet-18).

## Roles & Scope
Data Science, Machine Learning, Computer Vision, Dataset Engineering, Model Training, CLI UX Design, Visualization, Image Augmentation, Transformation Pipelines, Evaluation Automation, Optimization, Documentation.

## Authors
Full pipeline design, model training, and evaluation, etc.  
Made with 🤍 by:
- [algultse](https://github.com/N0fish)
- [ankhabar](https://github.com/UrbanSamuraii)
- [wstygg](https://github.com/TheWeaklessOne)


|                                                                   |                                                                        |
|:-----------------------------------------------------------------:|:----------------------------------------------------------------------:|
| ![](./subject/image_data/out_disrt/Analysis_of_the_Data_Set.png)  | ![](./subject/image_data/out_augment/6_types_of_data_augmentation.png) |
| ![](./subject/image_data/out_transfrm/Image_Transformation.png)   | ![](./subject/image_data/out_transfrm/Color_histogram.png)             |
| ![](./subject/image_data/out_train/train.png)                     | ![](./subject/image_data/out_predict/predict.png)                      |

> This project was developed as a team collaboration at Ecole 42 in October 2025.
