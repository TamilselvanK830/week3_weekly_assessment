import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from copy import deepcopy
np.random.seed(42)
torch.manual_seed(42)
data = load_breast_cancer()
X = data.data
y = data.target
print("Dataset Shape:", X.shape)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
train_df = pd.DataFrame(X_train)
train_df["target"] = y_train
train_df.to_csv("train_data.csv", index=False)
val_df = pd.DataFrame(X_val)
val_df["target"] = y_val
val_df.to_csv("val_data.csv", index=False)
class CsvDataset(Dataset):
    def __init__(self, file_path):
        data = pd.read_csv(file_path)

        self.X = torch.tensor(
            data.drop("target", axis=1).values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            data["target"].values,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]
train_dataset = CsvDataset("train_data.csv")
val_dataset = CsvDataset("val_data.csv")
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)
print("Training Samples:", len(train_dataset))
print("Validation Samples:", len(val_dataset))
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()

        self.layer1 = nn.Linear(30, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.layer2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.output = nn.Linear(32, 1)
    def forward(self, x):
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.output(x)

        return x
model = MLP()
total_params = sum(p.numel() for p in model.parameters())
print("\nModel:")
print(model)
print("Params:", total_params)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
epochs = 40
patience = 7
best_val_accuracy = 0
best_epoch = 0
counter = 0
best_model = deepcopy(model.state_dict())
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    val_accuracy = correct / total
    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {train_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_model = deepcopy(model.state_dict())
        counter = 0
    else:
        counter += 1
    if counter >= patience:
        print("\nEarly stopping triggered!")
        break
model.load_state_dict(best_model)
torch.save(model.state_dict(), "best_model.pth")
print("\nBest Val Accuracy:", round(best_val_accuracy, 4))
print("Best Epoch:", best_epoch)
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = model(inputs)
        predictions = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
original_accuracy = correct / total
print("\nOriginal Model Accuracy:", round(original_accuracy, 4))
new_model = MLP()
new_model.load_state_dict(
    torch.load("best_model.pth", map_location="cpu", weights_only=True)
)
new_model.eval()
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = new_model(inputs)
        predictions = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
reloaded_accuracy = correct / total
print("Reloaded Model Accuracy:", round(reloaded_accuracy, 4))
print(
    "Accuracy Identical:",
    original_accuracy == reloaded_accuracy
)
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_val)
logistic_accuracy = accuracy_score(
    y_val,
    logistic_predictions
)
print("\nLogistic Regression Accuracy:", round(logistic_accuracy, 4))