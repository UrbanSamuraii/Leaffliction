# Leaffliction
Проект по распознаванию болезней листьев (42, Leaffliction).  
<br>

## Установка (без Docker)
```bash
make install
source ~/.bashrc #эта команда перезапускает терминал, иначе не заработает норминет
make data
# скачает leaves.zip и распакует (./image)
```
<br>

### Установка norminette_python
Установка норминет уже есть в `make install`, но если НЕ нужно переустанавливать все библиотеки, то выполни команду:
```bash
make lint-install
source ~/.bashrc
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
make start #запустит main
```
```bash
make separator #для остальных файлов надо дописывать доп правила по запуску в makefile
```
##### для примера: `python3 srcs/cli/separator.py leaves/image` -> это тоже самое, что выше [make separator]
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