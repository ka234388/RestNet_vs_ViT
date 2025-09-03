# Evaluate.py file
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.models as models
import timm
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from PIL import Image
from tqdm import tqdm


DATASET_PATH = '/content/drive/MyDrive/FALL_2025_CVS/Structured'
RESULTS_DIR = '/content/drive/MyDrive/FALL_2025_CVS'

class HumanActionDataset(Dataset):
    def __init__(self, root_dir, split='test', transform=None):
        self.root_dir = root_dir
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

class ResNet18Model(nn.Module):
    def __init__(self, num_classes):
        super(ResNet18Model, self).__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
    def forward(self, x):
        return self.resnet(x)

class ViTModel(nn.Module):
    def __init__(self, num_classes):
        super(ViTModel, self).__init__()
        # SeTING the pretrained=False as i am loading my own trained weights
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
    def forward(self, x):
        return self.vit(x)

def evaluate_model(model, test_loader, device, model_name="Model"):
    model.to(device)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc=f"Evaluating {model_name}"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels

def plot_training_history(history, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    fig.suptitle(f'{model_name} Training History', fontsize=16)
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_title('Loss vs. Epochs'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True)
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Validation Accuracy')
    ax2.set_title('Accuracy vs. Epochs'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True)
    plt.savefig(f'{RESULTS_DIR}/{model_name.lower().replace(" ", "_")}_history.png')
    plt.show()

def plot_confusion_matrix(cm, class_names, model_name):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} - Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/{model_name.lower().replace(" ", "_")}_cm.png')
    plt.show()

# This function is to display sample predictions with text overlays on image
def display_predictions_with_overlay(model, test_loader, class_names, model_name, num_samples=12):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    # Get a batch of test images
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    # Make predictions
    with torch.no_grad():
        images_gpu = images.to(device)
        outputs = model(images_gpu)
        _, predicted = torch.max(outputs, 1)

        # Get confidence scores
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidences, _ = torch.max(probabilities, 1)

    # Create subplot
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle(f'{model_name} - Predictions with Text Overlay', fontsize=16)

    # Denormalization for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for i in range(min(num_samples, len(images))):
        row = i // 4
        col = i % 4

        # Denormalize image
        img = images[i].numpy().transpose((1, 2, 0))
        img = std * img + mean
        img = np.clip(img, 0, 1)
        # Display image
        axes[row, col].imshow(img)
        axes[row, col].axis('off')
        # Get prediction info
        true_label = class_names[labels[i]]
        pred_label = class_names[predicted[i]]
        confidence = confidences[i].item()

        # Create text overlay
        is_correct = labels[i] == predicted[i]
        color = 'green' if is_correct else 'red'

        # Add text overlay on image
        overlay_text = f'Pred: {pred_label}\nConf: {confidence:.3f}'
        axes[row, col].text(10, 30, overlay_text,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                           fontsize=10, color=color, weight='bold')

        # Add title with true label
        axes[row, col].set_title(f'True: {true_label}', fontsize=12,
                                color='black', weight='bold')

    plt.tight_layout()
    plt.savefig(f'/content/drive/MyDrive/FALL_2025_CVS/{model_name.lower().replace(" ", "_")}_predictions_overlay.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    # # Also save to Google Drive with timestamp
    # timestamp = time.strftime("%Y%m%d_%H%M%S")
    # plt.savefig(f'/content/drive/MyDrive/FALL_2025_CVS/{model_name.lower().replace(" ", "_")}_predictions_{timestamp}.png',
    #             dpi=300, bbox_inches='tight')

def display_sample_augmentations():
    # Get a sample image from dataset
    sample_img, sample_label = trainDataset[5]

    # Create different augmentation transforms
    augment_transforms = [
        transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()]),  # Original
        transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor()]),
        transforms.Compose([transforms.Resize((224, 224)), transforms.RandomRotation(30), transforms.ToTensor()]),
        transforms.Compose([transforms.Resize((224, 224)), transforms.ColorJitter(brightness=0.5, contrast=0.5), transforms.ToTensor()]),
    ]

    transform_names = ['Original', 'Horizontal Flip', 'Rotation', 'Color Jitter']

    # Load original PIL image
    img_path = trainDataset.image_paths[0]
    original_pil = Image.open(img_path).convert('RGB')

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Sample Augmentations - Class: {trainDataset.classes[sample_label]}', fontsize=16)

    for i, (transform, name) in enumerate(zip(augment_transforms, transform_names)):
        row = i // 2
        col = i % 2

        transformed_tensor = transform(original_pil)
        img_np = transformed_tensor.numpy().transpose((1, 2, 0))

        axes[row, col].imshow(img_np)
        axes[row, col].set_title(name, fontsize=14, weight='bold')
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/FALL_2025_CVS/sample_augmentations.png', dpi=300, bbox_inches='tight')
    # plt.show()

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Loading the dataset info and training history from the JSON file
    summary_path = f'{RESULTS_DIR}/training_results_summary.json'
    with open(summary_path, 'r') as f:
        results_summary = json.load(f)

    class_names = results_summary['dataset_info']['class_names']
    num_classes = results_summary['dataset_info']['num_classes']
    resnet_history = results_summary['resnet18']['training_history']
    vit_history = results_summary['vit']['training_history']

    # Setup the dataloader for test
    TestTransform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    testDataset = HumanActionDataset(DATASET_PATH, split='test', transform=TestTransform)
    test_loader = DataLoader(testDataset, batch_size=16, shuffle=False, num_workers=2)

    print("\n ******* Evaluating the ResNet-18 model ***********")
    resnet_model = ResNet18Model(num_classes)
    resnet_model.load_state_dict(torch.load(f'{RESULTS_DIR}/best_resnet-18.pth', map_location=device))
    resnet_preds, resnet_labels = evaluate_model(resnet_model, test_loader, device, "ResNet-18")

    resnet_acc = accuracy_score(resnet_labels, resnet_preds)
    resnet_report = classification_report(resnet_labels, resnet_preds, target_names=class_names)
    resnet_cm = confusion_matrix(resnet_labels, resnet_preds)

    print(f"ResNet-18 Test Accuracy: {resnet_acc:.4f}")
    print("ResNet-18 Classification Report:\n", resnet_report)

    print("\n *******Evaluating the Vision Transformer model ********")
    vit_model = ViTModel(num_classes)
    vit_model.load_state_dict(torch.load(f'{RESULTS_DIR}/best_vision_transformer.pth', map_location=device))
    vit_preds, vit_labels = evaluate_model(vit_model, test_loader, device, "Vision Transformer")

    vit_acc = accuracy_score(vit_labels, vit_preds)
    vit_report = classification_report(vit_labels, vit_preds, target_names=class_names)
    vit_cm = confusion_matrix(vit_labels, vit_preds)

    print(f"ViT Test Accuracy: {vit_acc:.4f}")
    print("ViT Classification Report:\n", vit_report)

    print("\n *******Generating Visualizations ******")
    plot_training_history(resnet_history, "ResNet-18")
    plot_training_history(vit_history, "Vision Transformer")
    plot_confusion_matrix(resnet_cm, class_names, "ResNet-18")
    plot_confusion_matrix(vit_cm, class_names, "Vision Transformer")

    display_predictions_with_overlay(resnet_model, test_loader, class_names, "ResNet-18", num_samples=12)
    display_predictions_with_overlay(vit_model,    test_loader, class_names, "Vision Transformer", num_samples=12)

    # Optional: quick augmentation collage from a sample
    # display_sample_augmentations(testDataset)


    print("\n The evluation and visualization completed.")