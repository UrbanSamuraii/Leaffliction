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
make start #запустит main что работает
```
```bash
make separator
make augmentation
make train
make predict IMG=srcs/test_images/Unit_test2/Grape_spot.JPG #предварительно установив папку test_images в srcs
# IMG=srcs/test_images/Unit_test1/Apple_healthy1.JPG
# IMG=srcs/test_images/Unit_test1/Apple_scab2.JPG
# IMG=srcs/test_images/Unit_test1/Apple_rust3.JPG
make dist  ROOT=./srcs/Apple
# make dist ROOT=./srcs/augmented_directory SAVE=./srcs/out_charts --no-print-directory - не работает пока
```

## Использование без makefile
```bash
source .venv/bin/activate
python3 srcs/predict.py srcs/test_images/Unit_test2/Grape_spot.JPG
```
```bash
deactivate # выйти
```

## (.venv)
- `Distribution.py` находясь внутри папки `srcs`
```bash
./Distribution.py ./Apple
./Distribution.py ./test_images/
./Distribution.py ./Apple --save ./data/out_charts
```

---
<br>

### Запуск через обыный терминал, но открытие файла через `docker`
`ps` пока нам это не нужно
```bash
make drun CMD='python3 srcs/cli/separator.py leaves/image'
make drun CMD='python3 srcs/cli/Distribution.py leaves/image/'
make drun CMD='python3 srcs/cli/Augmentation.py "leaves/image/apple_healthy/image (1).JPG"'
```
#TODO: как запустить train.py c докером? - отложено на неограниченное время

<br>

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