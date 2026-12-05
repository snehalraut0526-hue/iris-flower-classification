FROM python:3.11-slim

WORKDIR /app

COPY requirments.txt .
RUN pip install --no-cache-dir -r requirments.txt

COPY . .

RUN cd models && python train_classifier.py ../data/dataset.db model.pkl

EXPOSE 3001

WORKDIR /app/app
CMD ["python", "app.py"]