import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = CNN().to(device)
model.load_state_dict(torch.load("models/mnist_cnn.pth", map_location=device))
model.eval()
print("Model loaded successfully!")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)

indices = random.sample(range(len(test_dataset)), 16)
fig, axes = plt.subplots(4, 4, figsize=(8, 8))
fig.suptitle("CNN Predictions on MNIST Test Set", fontsize=14, fontweight="bold")

correct_count = 0
for i, idx in enumerate(indices):
    image, true_label = test_dataset[idx]
    with torch.no_grad():
        output    = model(image.unsqueeze(0).to(device))
        predicted = output.argmax(dim=1).item()
        confidence = torch.softmax(output, dim=1).max().item() * 100
    is_correct     = predicted == true_label
    correct_count += int(is_correct)
    ax = axes[i // 4][i % 4]
    ax.imshow(image.squeeze(), cmap="gray")
    ax.set_title(f"Pred: {predicted} ({confidence:.0f}%)\nTrue: {true_label}",
                 color="green" if is_correct else "red", fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig("models/predictions.png", dpi=150)
plt.show()
print(f"Correct: {correct_count}/16  ({correct_count/16*100:.0f}%)")