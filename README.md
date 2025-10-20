# Leaffliction
Проект по распознаванию болезней листьев (42, Leaffliction).  

## Установка (без Docker)
```bash
make install
make data
# скачает leaves.zip и распакует (./image)
```
## Использование без докера
```bash
make start #запустит main
```
```bash
make separator
```
это тоже самое что выше separator (python3 srcs/cli/separator.py leaves/image)

## Запуск отдельных с докером
```bash
make drun CMD='python3 srcs/cli/separator.py leaves/image'
make drun CMD='python3 srcs/cli/Distribution.py leaves/image/'
make drun CMD='python3 srcs/cli/Augmentation.py "leaves/image/apple_healthy/image (1).JPG"'
```
#TODO: как запустить train.py c докером пока не разобралась или без него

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