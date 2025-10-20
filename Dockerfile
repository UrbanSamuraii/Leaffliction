FROM python:3.11-slim

WORKDIR /app
COPY srcs ./srcs
# COPY requirements.txt .
# RUN pip install -U pip && pip install -r requirements.txt

# RUN echo "alias norminette_python='flake8'" >> /root/.bashrc

# COPY . .
# ENV PYTHONPATH=/app/src
# CMD ["/bin/bash"]
CMD ["python", "./srcs/main.py"]
