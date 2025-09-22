import requests
import numpy as np
from torchvision import datasets, transforms

# --- Load real MNIST test image ---
transform = transforms.Compose([transforms.ToTensor()])
mnist_test = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
img_tensor, label = mnist_test[8]   
img_array = img_tensor.squeeze(0).tolist()  # 28x28 list

# --- Send to FastAPI /predict ---
response = requests.post("http://localhost:8080/predict", json={"x": img_array})
print("True label:", label)
print("Predicted:", response.json())
