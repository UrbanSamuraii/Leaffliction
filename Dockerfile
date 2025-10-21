FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    bash git curl unzip \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -U pip && pip install -r requirements.txt
# norminette_python = flake8
# RUN pip install flake8 && \
#     echo "alias norminette_python='flake8'" >> /root/.bashrc && \
#     echo "alias norminette_python='flake8'" >> /etc/bash.bashrc
#TODO: пока не разобралась с нормой питона на докере

COPY srcs ./srcs
ENV PYTHONPATH=/app/srcs

CMD ["bash", "-lc", "sleep infinity"]