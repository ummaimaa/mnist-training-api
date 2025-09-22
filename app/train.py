import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleCNN
from utils import get_mnist_dataloaders

model = SimpleCNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

def train_one_epoch():
    train_loader, _ = get_mnist_dataloaders(batch_size=64)
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Training finished: avg loss = {total_loss/len(train_loader):.4f}")
