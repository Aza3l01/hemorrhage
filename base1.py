# made batch size 16, cuda 1

# ================= Configuration =================
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from transformers import ViTModel, ViTConfig
from torch.utils.data import DataLoader, Dataset
import os
from tqdm import tqdm
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

torch.cuda.set_device(2)
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================= Dataset Class =====================
class DualTaskHemorrhageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['no', 'yes']
        self.subclasses = ['lobar', 'deep', 'subtentorial']
        self.image_extensions = ('.jpg', '.jpeg', '.png', '.dcm')
        self.samples = []

        # Process normal cases (no hemorrhage)
        no_dir = os.path.join(root_dir, 'no')
        if os.path.exists(no_dir):
            for img_name in os.listdir(no_dir):
                img_path = os.path.join(no_dir, img_name)
                if self._is_valid_image(img_path):
                    self.samples.append({
                        'image_path': img_path,
                        'task1_label': 0,
                        'task2_label': -1  # Ignored for normal
                    })

        # Process hemorrhage cases
        for subclass in self.subclasses:
            subclass_dir = os.path.join(root_dir, 'yes', subclass)
            if os.path.exists(subclass_dir):
                for img_name in os.listdir(subclass_dir):
                    img_path = os.path.join(subclass_dir, img_name)
                    if self._is_valid_image(img_path):
                        self.samples.append({
                            'image_path': img_path,
                            'task1_label': 1,
                            'task2_label': self.subclasses.index(subclass)
                        })

    def _is_valid_image(self, path):
        """Check if path is a valid image file and not directory"""
        return (os.path.isfile(path) and 
                not os.path.isdir(path) and
                not path.startswith('.') and
                path.lower().endswith(self.image_extensions))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            sample = self.samples[idx]
            image = Image.open(sample['image_path']).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return {
                'image': image,
                'task1_label': sample['task1_label'],
                'task2_label': sample['task2_label']
            }
        except Exception as e:
            print(f"Error loading {sample['image_path']}: {str(e)}")
            # Return next valid sample
            return self[(idx + 1) % len(self)]

# ================= Model Architecture ================
class DTViT(nn.Module):
    def __init__(self, num_task1_classes=2, num_task2_classes=3):
        super(DTViT, self).__init__()
        
        # Load pre-trained ViT-Large
        config = ViTConfig.from_pretrained("google/vit-large-patch16-224")
        self.vit = ViTModel.from_pretrained(
            "google/vit-large-patch16-224",
            config=config
        )
        
        # Dual MLP decoders
        self.task1_head = nn.Sequential(
            nn.Linear(config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_task1_classes)
        )
        
        self.task2_head = nn.Sequential(
            nn.Linear(config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_task2_classes)
        )

    def forward(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        pooled_output = outputs.last_hidden_state[:, 0]
        
        task1_logits = self.task1_head(pooled_output)
        task2_logits = self.task2_head(pooled_output)
        
        return task1_logits, task2_logits

# ================= Data Transforms ===================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(15),
    transforms.RandomAdjustSharpness(2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ================= Data Loading ======================
dataset = DualTaskHemorrhageDataset(
    root_dir='/raid/home/minan/home/project/hemorrhage/hemorrhage_dataset/train',
    transform=train_transform
)

# Split dataset (80% train, 20% val)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(
    dataset, [train_size, val_size]
)

# Adjust validation transform
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(
    train_dataset, batch_size=128, shuffle=True, num_workers=4
)
val_loader = DataLoader(
    val_dataset, batch_size=128, shuffle=False, num_workers=4
)

# ================= Training Setup ====================
model = DTViT().to(device)
model = nn.DataParallel(model, device_ids=[2,3,6,7])

criterion_task1 = nn.CrossEntropyLoss()
criterion_task2 = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

best_val_acc = 0.0
best_epoch = 0

# ⭐⭐ Add confusion matrix saving function ⭐⭐
def save_confusion_matrix(cm, classes, filename, title):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

# ================= Training Loop =====================
best_val_acc = 0.0
best_epoch = 0

for epoch in range(5):
    # Training Phase
    model.train()
    train_loss = 0.0
    correct_task1 = 0
    correct_task2 = 0
    total = 0
    total_hemorrhage_samples = 0
    train_class_correct = {0: 0, 1: 0, 2: 0}
    train_class_total = {0: 0, 1: 0, 2: 0}
    
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]"):
        images = batch['image'].to(device)
        labels_task1 = batch['task1_label'].to(device)
        labels_task2 = batch['task2_label'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs1, outputs2 = model(images)
        
        # Calculate losses
        loss1 = criterion_task1(outputs1, labels_task1)
        loss2 = criterion_task2(outputs2, labels_task2)
        total_loss = loss1 + loss2
        
        # Backpropagation
        total_loss.backward()
        optimizer.step()
        
        # Update training metrics
        train_loss += total_loss.item()
        
        # Task 1 metrics
        _, predicted1 = torch.max(outputs1.data, 1)
        correct_task1 += (predicted1 == labels_task1).sum().item()
        
        # Task 2 metrics
        batch_size = labels_task1.size(0)
        mask = labels_task2 != -1
        total_hemorrhage_samples += mask.sum().item()
        
        if mask.any():
            masked_labels = labels_task2[mask]
            outputs2_masked = outputs2[mask]
            _, predicted2 = torch.max(outputs2_masked.data, 1)
            correct_task2 += (predicted2 == masked_labels).sum().item()
            
            # Per-class accuracy tracking
            for cls in [0, 1, 2]:
                cls_mask = (masked_labels == cls)
                train_class_total[cls] += cls_mask.sum().item()
                if cls_mask.any():
                    train_class_correct[cls] += (predicted2[cls_mask] == cls).sum().item()
        
        total += batch_size

    # Calculate training accuracies
    train_acc1 = 100 * correct_task1 / total
    train_acc2 = 100 * correct_task2 / total_hemorrhage_samples if total_hemorrhage_samples > 0 else 0.0
    train_acc2_per_class = {
        cls: 100 * train_class_correct[cls] / count if count > 0 else 0 
        for cls, count in train_class_total.items()
    }

    # Validation Phase
    model.eval()
    val_loss = 0.0
    val_correct1 = 0
    val_correct2 = 0
    val_total = 0
    val_total_hemorrhage_samples = 0
    val_class_correct = {0: 0, 1: 0, 2: 0}
    val_class_total = {0: 0, 1: 0, 2: 0}
    all_true_task1 = []
    all_pred_task1 = []
    all_true_task2 = []
    all_pred_task2 = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
            images = batch['image'].to(device)
            labels_task1 = batch['task1_label'].to(device)
            labels_task2 = batch['task2_label'].to(device)
            
            outputs1, outputs2 = model(images)
            
            # Calculate losses
            loss1 = criterion_task1(outputs1, labels_task1)
            loss2 = criterion_task2(outputs2, labels_task2)
            total_loss = loss1 + loss2
            val_loss += total_loss.item()
            
            # Task 1 predictions
            _, predicted1 = torch.max(outputs1.data, 1)
            val_correct1 += (predicted1 == labels_task1).sum().item()
            
            # Collect labels for confusion matrix
            all_true_task1.extend(labels_task1.cpu().numpy())
            all_pred_task1.extend(predicted1.cpu().numpy())
            
            # Task 2 processing
            batch_size = labels_task1.size(0)
            mask = labels_task2 != -1
            val_total_hemorrhage_samples += mask.sum().item()
            
            if mask.any():
                masked_labels = labels_task2[mask]
                outputs2_masked = outputs2[mask]
                _, predicted2 = torch.max(outputs2_masked.data, 1)
                val_correct2 += (predicted2 == masked_labels).sum().item()
                
                # Collect subtype labels
                all_true_task2.extend(masked_labels.cpu().numpy())
                all_pred_task2.extend(predicted2.cpu().numpy())
                
                # Per-class accuracy tracking
                for cls in [0, 1, 2]:
                    cls_mask = (masked_labels == cls)
                    val_class_total[cls] += cls_mask.sum().item()
                    if cls_mask.any():
                        val_class_correct[cls] += (predicted2[cls_mask] == cls).sum().item()
            
            val_total += batch_size

    # Calculate validation metrics
    val_acc1 = 100 * val_correct1 / val_total if val_total > 0 else 0.0
    val_acc2 = 100 * val_correct2 / val_total_hemorrhage_samples if val_total_hemorrhage_samples > 0 else 0.0
    val_acc2_per_class = {
        cls: 100 * val_class_correct[cls] / count if count > 0 else 0 
        for cls, count in val_class_total.items()
    }

    # Update best model and save confusion matrices
    if val_acc1 > best_val_acc:
        best_val_acc = val_acc1
        best_epoch = epoch + 1
        torch.save(model.state_dict(), f"best_dtvit_epoch{epoch+1}.pth")
        
        # Generate and save confusion matrices
        cm_task1 = confusion_matrix(all_true_task1, all_pred_task1, labels=[0, 1])
        save_confusion_matrix(cm_task1, 
                            ['Normal', 'Hemorrhage'], 
                            f'best_task1_cm_epoch{best_epoch}.png',
                            'Hemorrhage Detection Confusion Matrix')
        
        if len(all_true_task2) > 0:
            cm_task2 = confusion_matrix(all_true_task2, all_pred_task2, labels=[0, 1, 2])
            save_confusion_matrix(cm_task2,
                                ['Lobar', 'Deep', 'Subtentorial'],
                                f'best_task2_cm_epoch{best_epoch}.png',
                                'Hemorrhage Subtype Confusion Matrix')

    # Print epoch results
    print(f"\nEpoch {epoch+1}/10 Results:")
    print(f"[Train] Loss: {train_loss/len(train_loader):.4f} | Acc1: {train_acc1:.2f}% | Task2 Acc: {train_acc2:.2f}%")
    print(f"[Val]   Loss: {val_loss/len(val_loader):.4f} | Acc1: {val_acc1:.2f}% | Task2 Acc: {val_acc2:.2f}%")
    print("Task2 Class Accuracy (Train/Val):")
    print(f"  Lobar:    {train_acc2_per_class[0]:6.2f}% / {val_acc2_per_class[0]:6.2f}%")
    print(f"  Deep:     {train_acc2_per_class[1]:6.2f}% / {val_acc2_per_class[1]:6.2f}%")
    print(f"  Subtent:  {train_acc2_per_class[2]:6.2f}% / {val_acc2_per_class[2]:6.2f}%")
    print("-" * 80)

# Final report
print("\n\n=== Training Complete ===")
print(f"Best model from epoch {best_epoch} with validation accuracy: {best_val_acc:.2f}%")
print(f"Confusion matrices saved as:")
print(f"  - best_task1_cm_epoch{best_epoch}.png")
print(f"  - best_task2_cm_epoch{best_epoch}.png (if applicable)")