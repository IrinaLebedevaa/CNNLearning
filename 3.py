# Дообучение сети
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
# from tqdm import tqdm_notebook


transform_train = transforms.Compose([  #преобразование картинок
    transforms.Resize((50, 50)),  # изменение размера изображения
    transforms.ToTensor(),  # переводит картинку в тензор
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # нормализация - изменяет распределение чисел в матрице каждого канала изображения
])

transform_val = transforms.Compose([
    transforms.Resize((50, 50)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

train_data = datasets.ImageFolder("cats_and_dogs_filtered/train/", transform=transform_train)  #transform - преобразование картинок
test_data = datasets.ImageFolder("cats_and_dogs_filtered/validation", transform=transform_val)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

dataiter = iter(train_loader)  # получаем батчи

images, labels = next(dataiter)  # переходим к следующему


# переходим к обучению сети VGG16

vgg16 = models.vgg16(pretrained=True)  # загружаем модель, которую будем дообучать pretrained=True - хотим загрузить модель уже с обученными весами
vgg16.classifier = nn.Sequential(*list(vgg16.classifier.children())[:-1])  #убираем последний выходной слой, тк нам надо 2 нейрона, а в обученной модели их дофига

class New_VGG16(nn.Module):
    def __init__(self):
        super(New_VGG16, self).__init__()
        self.vgg16 = vgg16
        for param in self.vgg16.features.parameters():
            param.requires_grad = False  #замораживаем веса
        self.fc = nn.Linear(4096, 2)

    def forward(self, x):
        x = self.vgg16(x)
        x = self.fc(x)
        return x

model = New_VGG16()

def train(model, train_loader, test_loader,
          num_epochs=10, lr=0.001, device="cuda"):
    # Отправляем модель на GPU (если есть)
    model = model.to(device)

    # Функция потерь (например, кросс-энтропия для классификации)
    criterion = nn.CrossEntropyLoss()

    # Оптимизатор (SGD или Adam)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()  # режим обучения
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()           # обнуляем градиенты
            outputs = model(images)         # прямой проход
            loss = criterion(outputs, labels)  # считаем loss
            loss.backward()                 # обратное распространение
            optimizer.step()                # шаг оптимизации

            running_loss += loss.item()

        # ---- Оценка на тесте ----
        model.eval()
        correct, total = 0, 0
        test_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}], "
              f"Train Loss: {running_loss/len(train_loader):.4f}, "
              f"Test Loss: {test_loss/len(test_loader):.4f}, "
              f"Test Acc: {acc:.2f}%")
train(model, train_loader, test_loader)

test_dataiter = iter(test_loader)
images, labels = next(test_dataiter)

accuracy_score = accuracy_score(labels.numpy(), np.argmax(model.forward(images).detach().numpy(), axis=1))



