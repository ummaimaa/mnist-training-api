FROM python:3.11-slim

WORKDIR /app

COPY ./app /app
COPY requirements.txt /app/

RUN apt-get update && apt-get install -y wget && \
    pip install --no-cache-dir -r requirements.txt && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Pre-download MNIST
RUN python -c "from torchvision import datasets, transforms; datasets.MNIST(root='./data', download=True, transform=transforms.ToTensor())"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

