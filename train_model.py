import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# Configuration
CSV_FILE = "dataset.csv"
MODEL_FILE = "sign_model.pth"
EPOCHS = 80
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# 1. Select device (RTX 4060 via CUDA)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

# 2. Load and preprocess dataset
df = pd.read_csv(CSV_FILE)
X = df.iloc[:, 1:].values.astype("float32")
y_raw = df.iloc[:, 0].values

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)
classes = label_encoder.classes_.tolist()
print(f"Loaded {len(df)} samples across {len(classes)} classes: {classes}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test, dtype=torch.long))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# 3. Define lightweight MLP classifier
class HandSignMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = HandSignMLP(input_size=X.shape[1], num_classes=len(classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 4. Training loop
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch [{epoch}/{EPOCHS}] - Loss: {running_loss / len(train_loader):.4f}")

# 5. Evaluate on test set
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        preds = model(batch_X).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(batch_y.numpy())

print("\nEvaluation Report")
print(classification_report(all_labels, all_preds, target_names=classes))

# 6. Save model weights + class names together
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "input_size": X.shape[1],
    },
    MODEL_FILE,
)
print(f"Saved trained model to {MODEL_FILE}")