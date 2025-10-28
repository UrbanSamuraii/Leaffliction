# Leaffliction
Проект по распознаванию болезней листьев (42, Leaffliction).  
<br>

## Установка (без Docker)
```bash
make install
source ~/.bashrc #эта команда перезапускает терминал, иначе не заработает норминет
make data
# скачает leaves.zip и распакует в папки (./srcs/Apple ./srcs/Grape)
```
<br>

### Установка norminette_python
Установка норминет уже есть в `make install`, но если НЕ нужно переустанавливать все библиотеки, то выполни команду:
```bash
make lint-install
source ~/.bashrc # затем перезапустить терминал этой командой
```

## Проверка, что установлен `flake8`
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
---
<br>

## Использование без докера
```bash
make start #запустит main и покажет сайт с redmi
```

## (.venv) начало работы
```bash
source .venv/bin/activate
cd srcs
```

- пример:
```bash
./predict.py ./test_images/Unit_test2/Grape_spot.JPG
./predict.py ./Apple/apple_healthy/image\ \(1\).JPG
```

## test Distribution
```bash
./Distribution.py ./Apple
./Distribution.py ./Grape
./Distribution.py ./test_images/
./Distribution.py ./augmented_directory
./Distribution.py ./Apple --save ./data/out_charts
```

## test Augmentation
```bash
./Augmentation.py ./Apple/apple_healthy/image\ \(1\).JPG
./Augmentation.py ./Apple
./Augmentation.py ./Grape
```

## test Transformation
```bash
./Transformation.py ./Apple/Apple_healthy/image\ \(1\).JPG       
./Transformation.py ./test_images/Unit_test2/Grape_Black_rot1.JPG
./Transformation.py ./Apple/apple_healthy/image\ \(0\).JPG # не существует 0, это ручной тест
```

## Выйти из (.venv)
```bash
deactivate
```
---
<br>

## автоматизация программ через make без (.venv)
```bash
make separator
make train
make predict IMG=srcs/test_images/Unit_test2/Grape_spot.JPG #предварительно установив папку test_images в srcs
# IMG=srcs/test_images/Unit_test1/Apple_healthy1.JPG
# IMG=srcs/test_images/Unit_test1/Apple_scab2.JPG
# IMG=srcs/test_images/Unit_test1/Apple_rust3.JPG
make dist  ROOT=./srcs/Apple
# make dist ROOT=./srcs/augmented_directory SAVE=./srcs/out_charts --no-print-directory - не работает пока
make augment "ROOT=./srcs/Apple/apple_healthy/image\ \(1\).JPG" #PS работает не корректно как через .venv
```

---
<br>

### Запуск через `docker`
`ps` пока нам это не нужно
```bash
make drun CMD='python3 srcs/cli/separator.py leaves/image'
make drun CMD='python3 srcs/cli/Distribution.py leaves/image/'
make drun CMD='python3 srcs/cli/Augmentation.py "leaves/image/apple_healthy/image (1).JPG"'
```
#TODO: не протестированы новые программы

<br>

# ResNet18

## 
Я выбрал ResNet, поскольку это классическая модель для решения задач компьютерного зрения. "Принципы её работы абсолютно понятны и запуск её на любом устройстве вызывает только покой и умиротворение"(с). Как и любая другая нейросеть решающая подобную задачу ResNet делится на два принципиальных блока: блок извлекающий признаки (feature extractor) и блок классификатор — в данном случае полносвязный слой (FC). За классификацию в ResNet отвечает последний полносвязный слой (FC). Делает он это на основе вектора признаков размерность которого (1, 512) для ResNet-18. Другими словами из изображения извлекаются (какие-то) признаки в размере 512 штук и подаются на вход полносвязного слоя. Полносвязный слой в свою очередь выдает вероятность объекта (с данными признаками) принадлежать к тому или иному классу.
Source: https://habr.com/ru/articles/830836/


# leaffliction lib

## Установленные библиотеки в requirements.txt
Все используемые библиотеки надо добавилять в requirements.txt, и потом делать make install, чтобы их обновить.
- `numpy`           математика, работа с массивами (везде: обработка изображений, метрики, статистика)
- `pillow`          открытие/сохранение изображений (PIL)
- `matplotlib`      построение графиков, визуализация распределений (Distribution.py)
- `scikit-image`    фильтры, повороты, морфология, ресайзы (для Transformation.py)
- `tqdm`            красивые прогресс-бары при циклах
- `click`           библиотека для удобных CLI-интерфейсов (python script.py --arg value)
- `pyyaml`          чтение/запись YAML-конфигов (например, настройки augmentations)
- `rich`            цветной вывод в консоли и таблицы
- `scikit-learn`    метрики, разбиение train/test, confusion matrix и т.п.
- `opencv-python-headless`    обработка изображений, resize/blur/affine без GUI; вариант «headless», т.е. без X11-зависимостей
- `--extra-index-url https://download.pytorch.org/whl/cpu`    говорит pip, где искать колёса PyTorch для CPU
- `torch`           основная библиотека обучения нейросетей
- `torchvision`     готовые архитектуры (resnet18), аугментации, загрузка изображений
- `streamlit`       интерактивный веб-интерфейс для визуализации и тестирования (например, превью аугментаций или предсказаний модели)
- `rembg`           инструмент для удаления фона изображений
- `plantcv`         пакет программного обеспечения для анализа изображений с открытым исходным кодом, специально разработанный для растениеводства.
- `albumentations`  библиотека продвинутых аугментаций изображений (Elastic, GridDistortion, ShiftScaleRotate и др.)
- `opencv-python-headless`    обработка изображений и геометрические преобразования без GUI-зависимостей
