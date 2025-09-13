import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BATCH_SIZE = 64  # сколько картинок кидаем за раз
EPOCHS = 5  # 5 число проходов по всему train-набору
LR = 0.01  # начальная скорость обучения

# --- 2. Подготовка данных ---
transform = transforms.Compose([
    transforms.ToTensor(),  # ToTensor() превращает PIL-изображение (0–255) в тензор float32 с диапазоном [0.0,1.0] и форму [C,H,W] (для MNIST это [1,28,28])
    transforms.Normalize((0.1307,), (0.3081,))   # нормализация
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)  #DataLoader даёт батчи; shuffle=True на трейне — обязательно
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. Определение CNN ---
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)   # (1 канал → 32 фильтра, ядро 3x3)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)  # (32 → 64)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)       # 9216 = 64*12*12 (после свёрток и пулинга)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)       # [B, 1, 28, 28] -> [B, 32, 26, 26]
        x = F.relu(x)
        x = self.conv2(x)       # -> [B, 64, 24, 24]
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # -> [B, 64, 12, 12] MaxPool2d(2): уменьшает каждую размерность вдвое: 24 → 12.
        x = self.dropout1(x)
        x = torch.flatten(x, 1) # -> [B, 9216]
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)         # -> [B, 10]
        return x

model = CNN()

# --- 4. Loss и Optimizer ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)  # оптимизатор

# --- 5. Цикл обучения ---
for epoch in range(1, EPOCHS+1):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data, target

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Эпоха {epoch}, Средний loss: {total_loss/len(train_loader):.4f}")

    # --- 6. Тест ---
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data, target
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    acc = 100. * correct / len(test_loader.dataset)
    print(f"Точность на тесте: {acc:.2f}%")

# --- 7. Сохраняем модель ---
torch.save(model.state_dict(), "mnist_cnn.pth")
print("✅ Модель сохранена в mnist_cnn.pth")
