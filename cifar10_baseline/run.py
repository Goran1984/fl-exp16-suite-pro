import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import csv

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Image transformations for CIFAR-10
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# Load CIFAR-10 dataset
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)  # Updated batch size to 64

# Model definition
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.fc1 = nn.Linear(2048, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

# Client update
def client_update(client_model, optimizer, train_loader, epochs=3):  # Updated epochs to 10
    client_model.train()
    for _ in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = client_model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
    return loss.item()

# Server aggregation
def server_aggregate(global_model, client_models):
    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))], 0).mean(0)
    global_model.load_state_dict(global_dict)
    for model in client_models:
        model.load_state_dict(global_model.state_dict())

# Test function
def test(global_model, test_loader):
    global_model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = global_model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    acc = correct / len(test_loader.dataset)
    return test_loss, acc

# Non-IID (Pathological) distribution with 10 clients, each having 2 classes
num_clients = 10  # Updated to 10 clients
num_selected = 10  # All 10 clients participate in each round
num_rounds = 50  # Updated to 50 rounds
epochs = 3  # Updated to 10 epochs
batch_size = 64  # Updated to 64

traindata = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
targets_tensor = torch.tensor(traindata.targets)
target_labels = torch.stack([targets_tensor == i for i in range(10)])
target_labels_split = []
for i in range(5):  # 5 groups for 10 clients (2 classes each)
    indices = torch.where(target_labels[(2 * i):(2 * (i + 1))].sum(0))[0]
    target_labels_split += torch.split(indices, int(50000 / num_clients))  # 5000 samples per client
traindata_split = [torch.utils.data.Subset(traindata, tl) for tl in target_labels_split]
train_loader = [torch.utils.data.DataLoader(x, batch_size=batch_size, shuffle=True) for x in traindata_split]
total_samples = sum(len(loader.dataset) for loader in train_loader)

# Verify total samples match dataset size
assert total_samples == 50000, f"Expected 50000 samples, got {total_samples}"

# Instantiate models and optimizers
global_model = Net().to(device)
client_models = [Net().to(device) for _ in range(num_clients)]  # Updated to 10 client models
for model in client_models:
    model.load_state_dict(global_model.state_dict())
#opt = [optim.SGD(model.parameters(), lr=0.01, momentum=0.9) for model in client_models]  # Added momentum=0.9
opt = [optim.SGD(model.parameters(), lr=0.1) for model in client_models]  # Added momentum=0.9

# Training loop
round_metrics = []
for r in tqdm(range(num_rounds)):
    client_idx = np.arange(num_clients)  # Use all 10 clients every round (no random selection needed)
    selected_train_loaders = [train_loader[i] for i in client_idx]

    loss = 0
    for i in range(num_selected):
        loss += client_update(client_models[i], opt[i], selected_train_loaders[i], epochs=epochs)

    server_aggregate(global_model, client_models)
    test_loss, acc = test(global_model, test_loader)

    print(f'Round {r}: avg train loss {loss / num_selected:.3f} | test loss {test_loss:.3f} | test acc: {acc:.3f}')
    round_metrics.append({'round': r + 1, 'test_loss': test_loss, 'test_acc': acc})

# Save metrics
# Save metrics
with open('CIFAR-BASE-EPOC-3-lr-1-round_metrics_baseline.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=['round', 'test_loss', 'test_acc', 'avg_reduction_percentage'])
    writer.writeheader()
    for metrics in round_metrics:
        writer.writerow(metrics)

# Final evaluation
final_test_loss, final_test_acc = test(global_model, test_loader)
print(f'Final Test Loss: {final_test_loss:.3f}, Final Test Accuracy: {final_test_acc:.3f}')