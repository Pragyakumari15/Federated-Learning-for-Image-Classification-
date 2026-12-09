"""
Federated Learning Simulation for Medical Imaging
=================================================

This script implements a federated learning (FL) simulation using
the Flower (flwr) framework and PyTorch. It is designed for medical
imaging tasks and demonstrates how to integrate heterogeneity-aware
models such as FedBN within a federated setting.

Author: Akuila Pohiva
Date: August 2025
"""

import argparse
import collections
import os
import os.path
import csv
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, random_split

    import torchvision.transforms as transforms
    from torchvision.datasets import ImageFolder
except ImportError as e:
    raise ImportError(
        "Missing required packages. Please install torch and torchvision: "
        "pip install torch torchvision"
    ) from e

try:
    import flwr as fl
except ImportError as e:
    raise ImportError(
        "Missing Flower framework. Please install with: pip install flwr[simulation]"
    ) from e


######################################################################
# Dataset loading and preparation
######################################################################

def download_kaggle_datasets(base_dir: str) -> List[str]:
    """Download medical datasets from Kaggle.
    
    Parameters
    ----------
    base_dir : str
        Base directory where datasets will be stored
        
    Returns
    -------
    List[str]
        Paths to the three dataset directories
    """
    import os
    import shutil
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    # Define datasets to download
    kaggle_datasets = {
        "brain_mri": {
            "dataset": "navoneel/brain-mri-images-for-brain-tumor-detection",
            "classes": ["no", "yes"],  # no tumor / yes tumor
            "class_mapping": {"no": "normal", "yes": "tumor"}
        },
        "chest_xray": {
            "dataset": "tawsifurrahman/covid19-radiography-database",
            "classes": ["Normal", "COVID"],
            "class_mapping": {"Normal": "normal", "COVID": "covid"}
        },
        "retina": {
            "dataset": "tanlikesmath/diabetic-retinopathy-resized",
            "classes": ["0", "4"],  # 0: no DR, 4: Proliferative DR
            "class_mapping": {"0": "normal", "4": "severe_dr"}
        }
    }
    
    dataset_paths = []
    
    for dataset_name, info in kaggle_datasets.items():
        dataset_dir = os.path.join(base_dir, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)
        print(f"\nDownloading {dataset_name} dataset...")
        
        # Download dataset
        api.dataset_download_files(info["dataset"], path=dataset_dir, unzip=True)
        
        # Organize files into proper directory structure
        for class_name in info["classes"]:
            src_dir = os.path.join(dataset_dir, class_name)
            if os.path.exists(src_dir):
                dst_dir = os.path.join(dataset_dir, info["class_mapping"][class_name])
                if not os.path.exists(dst_dir):
                    os.makedirs(dst_dir, exist_ok=True)
                    # Move files
                    for img_file in os.listdir(src_dir):
                        if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            src_path = os.path.join(src_dir, img_file)
                            dst_path = os.path.join(dst_dir, img_file)
                            shutil.copy2(src_path, dst_path)
                            print(f"Copied {img_file} to {dst_dir}")
        
        dataset_paths.append(dataset_dir)
        print(f"Downloaded and organized {dataset_name} dataset")
    
    return dataset_paths

def load_dataset(data_dir: str, num_clients: int) -> List[Tuple[Dataset, Dataset]]:
    """Load a medical imaging dataset and split it among clients.

    Parameters
    ----------
    data_dir : str
        Path to the root directory of the dataset
    num_clients : int
        Number of clients to create

    Returns
    -------
    List[Tuple[Dataset, Dataset]]
        A list of (train_dataset, test_dataset) pairs for each client
    """
    # Define transforms for training and testing
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Create a binary classification dataset
    if os.path.isdir(data_dir):
        samples = []
        for class_name in os.listdir(data_dir):
            class_dir = os.path.join(data_dir, class_name)
            if os.path.isdir(class_dir):
                # Map classes to binary: normal=0, anything else=1
                target = 0 if class_name == "normal" else 1
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG')):
                        img_path = os.path.join(class_dir, img_name)
                        samples.append((img_path, target))

        # Create a dataset with our binary labels
        class BinaryMedicalDataset(Dataset):
            def __init__(self, samples, transform=None):
                self.samples = samples
                self.transform = transform

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, idx):
                img_path, target = self.samples[idx]
                img = Image.open(img_path).convert('RGB')
                if self.transform:
                    img = self.transform(img)
                return img, target

        dataset = BinaryMedicalDataset(samples, transform=train_transform)
    else:
        # Fallback: create a synthetic dataset if directory does not exist
        print(
            f"Warning: dataset directory '{data_dir}' not found. "
            "Using synthetic data for demonstration purposes."
        )
        # Create dummy images (random noise) and labels
        class DummyMedicalDataset(Dataset):
            def __init__(self, n_samples: int = 1000):
                self.images = torch.rand(n_samples, 3, 224, 224)
                self.labels = torch.randint(0, 2, (n_samples,))

            def __len__(self):
                return len(self.images)

            def __getitem__(self, idx):
                return self.images[idx], self.labels[idx]

        dataset = DummyMedicalDataset(n_samples=5000)

    # Split dataset into train/test sets for each client
    total_size = len(dataset)
    base_size = total_size // num_clients
    remainder = total_size % num_clients
    split_sizes = [base_size + 1 if i < remainder else base_size 
                  for i in range(num_clients)]
    
    client_datasets = random_split(dataset, split_sizes)
    clients_data = []
    
    for client_ds in client_datasets:
        # Split each client's data into train/test (80/20)
        n_total = len(client_ds)
        n_train = int(0.8 * n_total)
        n_test = n_total - n_train
        train_ds, test_ds = random_split(client_ds, [n_train, n_test])
        clients_data.append((train_ds, test_ds))

    return clients_data


######################################################################
# Model definition
######################################################################

class MedicalCNN(nn.Module):
    """CNN architecture for medical image classification.
    
    Features:
    - Multiple convolutional blocks with increasing channels
    - Batch normalization for stable training
    - Dropout for regularization
    - Adaptive pooling for variable input sizes
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            # Initial convolution block
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),

            # Second convolution block
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),

            # Third convolution block
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.4),

            # Fourth convolution block
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


######################################################################
# Federated client implementation
######################################################################

class MedicalClient(fl.client.NumPyClient):
    """Flower client implementing local training and evaluation."""

    def __init__(self, model: nn.Module, train_ds: Dataset, 
                 test_ds: Dataset, device: torch.device):
        self.model = model
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.device = device

    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.Tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        train_loader = DataLoader(self.train_ds, batch_size=32, shuffle=True)
        
        # Local training
        optimizer = torch.optim.Adam(self.model.parameters())
        self.model.train()
        
        total_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(self.device), target.to(self.device)
            optimizer.zero_grad()
            output = self.model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        return self.get_parameters({}), len(self.train_ds), {
            "loss": total_loss / len(train_loader)
        }

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        test_loader = DataLoader(self.test_ds, batch_size=32)
        
        # Evaluation
        correct, total = 0, 0
        loss = 0.0
        self.model.eval()
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                loss += F.cross_entropy(outputs, target).item()
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = correct / total
        return loss, len(self.test_ds), {"accuracy": accuracy}


######################################################################
# FedBN Strategy implementation
######################################################################

class FedBNStrategy(fl.server.strategy.FedAvg):
    """Federated learning strategy implementing FedBN.
    
    FedBN keeps each client's batch-normalization layers local during
    aggregation, which helps handle feature distribution shifts across
    clients. See: https://arxiv.org/abs/2102.03448
    """

    def aggregate_fit(self, rnd: int, results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]], failures: List[BaseException]) -> Tuple[List[np.ndarray], Dict]:
        # Collect weights and metrics
        if not results:
            return None, {}
        
        # Convert parameters to numpy arrays
        weights = [result.parameters for _, result in results]
        parameters_list = [fl.common.parameters_to_ndarrays(w) for w in weights]

        # Compute total examples
        total_examples = sum(result.num_examples for _, result in results)

        # Initialize aggregated parameters
        new_params = [np.zeros_like(p) for p in parameters_list[0]]

        # Identify BN layer indices
        dummy_model = MedicalCNN()
        bn_indices = [i for i, (name, _) in enumerate(dummy_model.state_dict().items()) 
                     if "bn" in name]

        # Aggregate parameters except BN layers
        for params, (_, result) in zip(parameters_list, results):
            num_examples = result.num_examples
            for i, p in enumerate(params):
                if i in bn_indices:
                    continue  # Skip BN layers
                new_params[i] += p * (num_examples / total_examples)

        # Keep BN parameters from first client
        for idx in bn_indices:
            new_params[idx] = parameters_list[0][idx]

        # Aggregate metrics
        metrics = {}
        for _, result in results:
            for k, v in result.metrics.items():
                metrics.setdefault(k, 0.0)
                metrics[k] += v * (result.num_examples / total_examples)

        aggregated = fl.common.ndarrays_to_parameters(new_params)
        return aggregated, metrics


######################################################################
# Main simulation driver
######################################################################

def main() -> None:
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Federated Learning for Medical Imaging")
    parser.add_argument("--data_dir", type=str, default="./datasets/chest_xray",
                      help="Path to the dataset directory")
    parser.add_argument("--clients", type=int, default=3,
                      help="Number of federated clients")
    parser.add_argument("--rounds", type=int, default=3,
                      help="Number of federated rounds")
    parser.add_argument("--use_fedbn", action="store_true",
                      help="Use FedBN strategy instead of FedAvg")
    args = parser.parse_args()

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Download or use existing datasets
    datasets_dir = os.path.dirname(os.path.abspath(args.data_dir))
    print("Downloading medical datasets from Kaggle...")
    dataset_paths = download_kaggle_datasets(datasets_dir)
    
    # Verify datasets
    for path in dataset_paths:
        if not os.path.exists(path) or not any(os.scandir(path)):
            raise FileNotFoundError(f"Dataset not found or empty: {path}")
    print("\nDatasets downloaded and organized successfully.")

    # Prepare client datasets
    client_datasets = [load_dataset(path, 1)[0] for path in dataset_paths]
    print(f"Loaded dataset and created {len(client_datasets)} client partitions.")

    # Train local models
    client_models = []
    for i in range(args.clients):
        model = MedicalCNN(num_classes=2).to(device)
        train_ds, test_ds = client_datasets[i]
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        
        # Training loop
        print(f"\nTraining Client {i+1}/{args.clients}")
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        # Track training progress
        training_losses = []
        
        model.train()
        for epoch in range(args.rounds):
            epoch_loss = 0.0
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss/len(train_loader)
            training_losses.append(avg_loss)
            print(f"Client {i+1}, Round {epoch+1}, Loss: {avg_loss:.4f}")
        
        # Save training metrics
        results_dir = "training_results"
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, f"client_{i+1}_training.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Round", "Loss"])
            for round_idx, loss in enumerate(training_losses, 1):
                writer.writerow([round_idx, loss])
        
        # Plot training progress
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, args.rounds + 1), training_losses, marker='o')
        plt.title(f"Client {i+1} Training Progress")
        plt.xlabel("Round")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.savefig(os.path.join(results_dir, f"client_{i+1}_training.png"))
        plt.close()
        
        client_models.append(model)
    
    # Aggregate models using FedAvg
    global_model = MedicalCNN(num_classes=2).to(device)
    global_dict = global_model.state_dict()
    
    print("\nAggregating models using FedAvg...")
    for key in global_dict.keys():
        params = [client_models[i].state_dict()[key].float() for i in range(args.clients)]
        global_dict[key] = torch.mean(torch.stack(params), dim=0).to(global_dict[key].dtype)
    
    global_model.load_state_dict(global_dict)
    
    print("\nEvaluating global model on each client's test set...")
    test_accuracies = []
    
    with open(os.path.join(results_dir, "test_accuracies.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Client", "Accuracy"])
        
        for i in range(args.clients):
            _, test_ds = client_datasets[i]
            test_loader = DataLoader(test_ds, batch_size=32)
            
            correct = 0
            total = 0
            model.eval()  # Set model to evaluation mode
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    outputs = global_model(data)
                    _, predicted = torch.max(outputs.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
            
            accuracy = 100 * correct / total
            test_accuracies.append(accuracy)
            print(f"Client {i+1} Test Accuracy: {accuracy:.2f}%")
            writer.writerow([f"Client {i+1}", accuracy])
    
    # Plot test accuracies
    plt.figure(figsize=(10, 5))
    plt.bar(range(1, args.clients + 1), test_accuracies)
    plt.title("Test Accuracy by Client")
    plt.xlabel("Client")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    for i, v in enumerate(test_accuracies):
        plt.text(i + 1, v + 1, f'{v:.1f}%', ha='center')
    plt.savefig(os.path.join(results_dir, "test_accuracies.png"))
    plt.close()
    
    # Plot combined results
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    for i in range(args.clients):
        with open(os.path.join(results_dir, f"client_{i+1}_training.csv"), "r") as f:
            reader = csv.DictReader(f)
            losses = [float(row["Loss"]) for row in reader]
        plt.plot(range(1, args.rounds + 1), losses, marker='o', label=f'Client {i+1}')
    plt.title("Training Loss Progress")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.bar(range(1, args.clients + 1), test_accuracies)
    plt.title("Test Accuracy by Client")
    plt.xlabel("Client")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    for i, v in enumerate(test_accuracies):
        plt.text(i + 1, v + 1, f'{v:.1f}%', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "combined_results.png"))
    plt.close()


if __name__ == "__main__":
    main()
