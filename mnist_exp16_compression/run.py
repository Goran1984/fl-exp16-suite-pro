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

# Image transformations for MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Load MNIST dataset
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)


# Model definition
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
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


# Compression function
def compress_tensor(ft, threshold=0.0001, max_zero_count=15):
    com_ft = []
    zerocount = 0
    for i in range(len(ft)):
        if abs(ft[i]) < threshold:
            zerocount += 1
            if zerocount >= max_zero_count:
                com_ft.append(float(zerocount))
                zerocount = 0
        else:
            if zerocount > 0:
                com_ft.append(float(zerocount))
                zerocount = 0
            com_ft.append(ft[i])
    if zerocount > 0:
        com_ft.append(float(zerocount))
    return com_ft


# Decompression function
def decompress_tensor(compressed_data, original_size):
    decom_mod = []
    i = 0
    while i < len(compressed_data):
        value = compressed_data[i]
        if isinstance(value, float) and value.is_integer() and value >= 1.0:
            zerocount = int(value)
            decom_mod.extend([0.0] * zerocount)
        else:
            decom_mod.append(value)
        i += 1
    if len(decom_mod) != original_size:
        raise ValueError(f"Decompressed tensor size {len(decom_mod)} does not match original size {original_size}")
    return torch.tensor(decom_mod, dtype=torch.float16)


# Helper function to calculate model size in KB
def get_model_size_in_kb(model_parameters, dtype=torch.float32):
    total_size = 0
    element_size = torch.tensor(1, dtype=dtype).element_size()
    for param in model_parameters.values():
        total_size += param.numel() * element_size
    return total_size / 1024  # Convert to KB


# Client update with compression
def client_update(client_model, optimizer, train_loader, global_params, client_idx, epochs=5):
    client_model.load_state_dict(global_params)
    client_model.train()
    for _ in range(epochs):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = client_model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

    local_params = client_model.state_dict()
    sm = {k: local_params[k] - global_params[k] for k in local_params}
    sm_float16 = {k: v.half() for k, v in sm.items()}

    # Size tracking
    float32_size_kb = get_model_size_in_kb(sm, torch.float32)
    # print(f"Client {client_idx} - Size of original SM in float32: {float32_size_kb:.2f} KB")

    compressed_sm = {k: compress_tensor(v.flatten().tolist()) for k, v in sm_float16.items()}
    compressed_size_kb = sum(len(compressed_sm[k]) * 2 for k in compressed_sm) / 1024  # 2 bytes per float16
    # print(f"Client {client_idx} - Size of compressed SM: {compressed_size_kb:.2f} KB")

    reduction_percentage = (1 - (compressed_size_kb / float32_size_kb)) * 100
    print(f"Client {client_idx} - Percentage reduction in size: {reduction_percentage:.2f}%")

    return compressed_sm, loss.item(), reduction_percentage  # Return reduction percentage


# Server aggregation with decompression
def server_aggregate(global_model, compressed_sms, client_models, global_params):
    new_params = {k: torch.zeros_like(v) for k, v in global_params.items()}
    original_shapes = {k: v.shape for k, v in global_params.items()}

    for i, compressed_sm in enumerate(compressed_sms):
        sm = {}
        for k, compressed_data in compressed_sm.items():
            original_size = torch.prod(torch.tensor(original_shapes[k])).item()
            decompressed = decompress_tensor(compressed_data, original_size)
            sm[k] = decompressed.reshape(original_shapes[k]).float()
        client_params = {k: global_params[k] + sm[k] for k in global_params}
        client_models[i].load_state_dict(client_params)

    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))],
                                     0).mean(0)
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


# Non-IID (Pathological) distribution
num_clients = 100
num_selected = 10
num_rounds = 100
epochs = 5
batch_size = 32

traindata = datasets.MNIST('./data', train=True, download=True, transform=transform)
target_labels = torch.stack([traindata.targets == i for i in range(10)])
target_labels_split = []
for i in range(5):
    indices = torch.where(target_labels[(2 * i):(2 * (i + 1))].sum(0))[0]
    target_labels_split += torch.split(indices, int(60000 / num_clients))
traindata_split = [torch.utils.data.Subset(traindata, tl) for tl in target_labels_split]
train_loader = [torch.utils.data.DataLoader(x, batch_size=batch_size, shuffle=True) for x in traindata_split]
total_samples = sum(len(loader.dataset) for loader in train_loader)

# Instantiate models and optimizers
global_model = Net().to(device)
client_models = [Net().to(device) for _ in range(num_selected)]
for model in client_models:
    model.load_state_dict(global_model.state_dict())
opt = [optim.SGD(model.parameters(), lr=0.1) for model in client_models]

# Training loop
round_metrics = []
for r in tqdm(range(num_rounds)):
    client_idx = np.random.permutation(num_clients)[:num_selected]
    selected_train_loaders = [train_loader[i] for i in client_idx]
    global_params = global_model.state_dict()

    compressed_sms = []
    loss = 0
    reduction_percentages = []  # Collect reduction percentages for this round
    for i, idx in enumerate(client_idx):
        compressed_sm, client_loss, reduction_percentage = client_update(client_models[i], opt[i],
                                                                         selected_train_loaders[i], global_params, idx,
                                                                         epochs)
        compressed_sms.append(compressed_sm)
        loss += client_loss
        reduction_percentages.append(reduction_percentage)

    server_aggregate(global_model, compressed_sms, client_models, global_params)
    test_loss, acc = test(global_model, test_loader)

    avg_reduction_percentage = np.mean(reduction_percentages)  # Calculate average reduction percentage
    print(
        f'Round {r}: avg train loss {loss / num_selected:.3f} | test loss {test_loss:.3f} | test acc: {acc:.3f} | avg reduction percentage: {avg_reduction_percentage:.2f}%')
    round_metrics.append(
        {'round': r + 1, 'test_loss': test_loss, 'test_acc': acc, 'avg_reduction_percentage': avg_reduction_percentage})

# Save metrics
with open('0001-round_metrics_compressed_V2.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=['round', 'test_loss', 'test_acc', 'avg_reduction_percentage'])
    writer.writeheader()
    for metrics in round_metrics:
        writer.writerow(metrics)

# Final evaluation
final_test_loss, final_test_acc = test(global_model, test_loader)
print(f'Final Test Loss: {final_test_loss:.3f}, Final Test Accuracy: {final_test_acc:.3f}')