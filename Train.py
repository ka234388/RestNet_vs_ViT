# Train.py file
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.models as models
import timm
import os
import json
import numpy as np
from PIL import Image
import time
from tqdm import tqdm
import logging
import csv
import sys
import shutil


# creating logger setup to write metrics in CSV File.
class CSVLogger:
    def __init__(self, filepath, fieldnames):
        self.filepath = filepath
        self.fieldnames = fieldnames
        with open(self.filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction='ignore')
            writer.writeheader()

    def log(self, data):
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction='ignore')
            writer.writerow(data)

# Setup logging for the training paart
LOG_DIR = '/content/drive/MyDrive/FALL_2025_CVS'
os.makedirs(LOG_DIR, exist_ok=True)
logger = logging.getLogger('human_action_recognition_train')
logger.setLevel(logging.INFO)
if logger.hasHandlers():
    logger.handlers.clear()
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(console_handler)
file_handler = logging.FileHandler(os.path.join(LOG_DIR, 'training_log.txt'), mode='w', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(file_handler)
logger.propagate = False

csv_log_path = '/content/drive/MyDrive/FALL_2025_CVS/training_progress.csv'
csv_logger = CSVLogger(csv_log_path, fieldnames=["epoch", "phase", "loss", "accuracy", "time_sec", "message"])

DATASET_PATH = '/content/drive/MyDrive/FALL_2025_CVS/Structured'
logger.info(f"Dataset path: {DATASET_PATH}")
print(f"Dataset path: {DATASET_PATH}")

# Creating class for the loading the images from the dataset
class HumanActionDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        splitdirectory = os.path.join(root_dir, split)
        self.classes = sorted([d for d in os.listdir(splitdirectory) if os.path.isdir(os.path.join(splitdirectory, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.image_paths = []
        self.labels = []
        for class_name in self.classes:
            class_dir = os.path.join(splitdirectory, class_name)
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(class_dir, img_name))
                    self.labels.append(self.class_to_idx[class_name])
        print(f"Loaded {len(self.image_paths)} images for {split} split from {splitdirectory}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


RestnetTrainTransform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
VitTrainTransform = transforms.Compose([
    transforms.Resize((256, 256)), transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
TestTransform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

BATCH_SIZE = 32

# creating speperate dataLoaders for each model common is testDataset
trainDataset = HumanActionDataset(DATASET_PATH, split='train', transform=RestnetTrainTransform)
train_loader = DataLoader(trainDataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

vitTrainDataset = HumanActionDataset(DATASET_PATH, split='train', transform=VitTrainTransform)
vit_train_loader = DataLoader(vitTrainDataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

testDataset = HumanActionDataset(DATASET_PATH, split='test', transform=TestTransform)
test_loader = DataLoader(testDataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

num_classes = len(trainDataset.classes)
print(f"Number of classes: {num_classes}")

# Model definitions
class ResNet18Model(nn.Module):
    def __init__(self, num_classes):
        super(ResNet18Model, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
    def forward(self, x):
        return self.resnet(x)

class ViTModel(nn.Module):
    def __init__(self, num_classes):
        super(ViTModel, self).__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=True)
        self.vit.head = nn.Linear(self.vit.head.in_features, num_classes)
    def forward(self, x):
        return self.vit(x)

def train_model(model, train_loader, test_loader, num_epochs=20, learning_rate=0.001, model_name="Model"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    logger.info(f"Training {model_name} on {device} with LR={learning_rate}")

    criterion = nn.CrossEntropyLoss()
    if "ViT" in model_name or "Vision" in model_name:
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'epoch_times': []}
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        model.train()
        running_loss, correct_predictions, total_samples = 0.0, 0, 0

        for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]'):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct_predictions / total_samples

        # Validation phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss /= len(test_loader)
        val_acc = 100. * val_correct / val_total
        scheduler.step()

        epoch_time = time.time() - epoch_start_time
        history['train_loss'].append(train_loss); history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)

        csv_logger.log({"epoch": epoch+1, "phase": "train", "loss": train_loss, "accuracy": train_acc, "time_sec": epoch_time, "message": f"{model_name} training"})
        csv_logger.log({"epoch": epoch+1, "phase": "val", "loss": val_loss, "accuracy": val_acc, "time_sec": epoch_time, "message": f"{model_name} validation"})

        logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | Time: {epoch_time:.2f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = f'/content/drive/MyDrive/FALL_2025_CVS/best_{model_name.lower().replace(" ", "_")}.pth'
            torch.save(model.state_dict(), save_path)
            logger.info(f"New best model saved to {save_path} with accuracy: {best_val_acc:.2f}%")

    logger.info(f"{model_name} training complete. Best validation accuracy: {best_val_acc:.2f}%")
    return history, best_val_acc

if __name__ == "__main__":
    resnet_model = ResNet18Model(num_classes)
    vit_model = ViTModel(num_classes)

    NUM_EPOCHS = 20
    RESNET_LR = 0.001
    VIT_LR = 0.0001

    logger.info("="*70 + "\nSTARTING THEE RESNET-18 MODEL TRAINING\n" + "="*70)
    resnet_history, resnet_best_acc = train_model(resnet_model, train_loader, test_loader, NUM_EPOCHS, RESNET_LR, "ResNet-18")

    logger.info("="*70 + "\nSTARTING VISION TRANSFORMER TRAINING\n" + "="*70)
    vit_history, vit_best_acc = train_model(vit_model, vit_train_loader, test_loader, NUM_EPOCHS, VIT_LR, "Vision Transformer")

    # Save final results summary to JSON
    results_summary = {
        'resnet18': {'best_val_accuracy': resnet_best_acc / 100, 'training_history': resnet_history},
        'vit': {'best_val_accuracy': vit_best_acc / 100, 'training_history': vit_history},
        'dataset_info': {'num_classes': num_classes, 'class_names': trainDataset.classes}
    }

    drive_results_path = '/content/drive/MyDrive/FALL_2025_CVS/training_results_summary.json'
    with open(drive_results_path, 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)

    logger.info(f"All training complete. Models and results summary saved to {LOG_DIR}")
    print("\n Training Finished.. ")