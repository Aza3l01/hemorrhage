# ================= Quick Notes =================

# batch size 32, cuda 3, removed some train_transform stuff, running 30 epochs, removed cuda 0, 1, 2, 3, 5
# augment and oversample subtentorial to reduce class imbalance

# ================= Configuration =================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from transformers import ViTModel, ViTConfig
from torch.utils.data import DataLoader, Dataset
import os
import math
from tqdm import tqdm
from PIL import Image
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
import numpy as np 
from sklearn.metrics import confusion_matrix  
import matplotlib.pyplot as plt  
import seaborn as sns 

torch.cuda.set_device(1)
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================= Rotary Positional Encoding =================
class RotaryPositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__() 
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def _rotate_half(self, x):
        return torch.cat((-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]), dim=-1)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)

    def apply_rotary_pos_emb(self, x, sin_cos):
        return (x * sin_cos.cos()) + (self._rotate_half(x) * sin_cos.sin())

# ================= RMSNorm =================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)

# ================= Modified ViT Self-Attention =================
class ViTSelfAttentionWithRoPE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        
        self.rotary_emb = RotaryPositionalEncoding(self.attention_head_size)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        seq_length = hidden_states.size()[1]
        sin_cos = self.rotary_emb(seq_length, hidden_states.device)
        
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        
        query_layer = self.rotary_emb.apply_rotary_pos_emb(query_layer, sin_cos)
        key_layer = self.rotary_emb.apply_rotary_pos_emb(key_layer, sin_cos)
        
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, self.transpose_for_scores(mixed_value_layer))
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        return context_layer.view(*new_context_layer_shape)

# ================= Modified DTViT Model =================
class DTViT(nn.Module):
    def __init__(self, num_task1_classes=2, num_task2_classes=3):
        super(DTViT, self).__init__()
        
        # Load pre-trained ViT config
        config = ViTConfig.from_pretrained("google/vit-large-patch16-224")
        
        # Replace original attention with our modified version
        config.__class__.attention = ViTSelfAttentionWithRoPE
        
        # Load model with modified attention
        self.vit = ViTModel.from_pretrained(
            "google/vit-large-patch16-224",
            config=config
        )
        
        # Replace LayerNorm with RMSNorm in MLP heads
        self.task1_head = nn.Sequential(
            nn.Linear(config.hidden_size, 512),
            nn.ReLU(),
            RMSNorm(512),
            nn.Dropout(0.1),
            nn.Linear(512, num_task1_classes)
        )
        
        self.task2_head = nn.Sequential(
            nn.Linear(config.hidden_size, 512),
            nn.ReLU(),
            RMSNorm(512),
            nn.Dropout(0.1),
            nn.Linear(512, num_task2_classes)
        )

    def forward(self, pixel_values):
        outputs = self.vit(pixel_values=pixel_values)
        pooled_output = outputs.last_hidden_state[:, 0]
        return self.task1_head(pooled_output), self.task2_head(pooled_output)

# ================= Dataset Class with Oversampling =====================
class DualTaskHemorrhageDataset(Dataset):
    def __init__(self, root_dir, transform=None, subtentorial_multiplier=2):
        self.root_dir = root_dir
        self.transform = transform
        self.subtentorial_multiplier = subtentorial_multiplier  # How many times to repeat subtentorial samples
        self.classes = ['no', 'yes']
        self.subclasses = ['lobar', 'deep', 'subtentorial']
        self.image_extensions = ('.jpg', '.jpeg', '.png', '.dcm')
        self.samples = []
        self.subtentorial_indices = []  # Track indices of subtentorial samples

        # Stronger augmentation for subtentorial class
        self.subtentorial_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(25),
            transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),
            transforms.RandomHorizontalFlip(p=0.7),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomAdjustSharpness(3),
            transforms.GaussianBlur(kernel_size=(5,5)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Process normal cases (no hemorrhage)
        no_dir = os.path.join(root_dir, 'no')
        if os.path.exists(no_dir):
            for img_name in os.listdir(no_dir):
                img_path = os.path.join(no_dir, img_name)
                if self._is_valid_image(img_path):
                    self.samples.append({
                        'image_path': img_path,
                        'task1_label': 0,
                        'task2_label': -1
                    })

        # Process hemorrhage cases with oversampling
        for subclass_idx, subclass in enumerate(self.subclasses):
            subclass_dir = os.path.join(root_dir, 'yes', subclass)
            if os.path.exists(subclass_dir):
                for img_name in os.listdir(subclass_dir):
                    img_path = os.path.join(subclass_dir, img_name)
                    if self._is_valid_image(img_path):
                        sample = {
                            'image_path': img_path,
                            'task1_label': 1,
                            'task2_label': subclass_idx
                        }
                        self.samples.append(sample)
                        
                        # Store subtentorial samples multiple times
                        if subclass == 'subtentorial':
                            self.subtentorial_indices.append(len(self.samples)-1)
                            for _ in range(self.subtentorial_multiplier-1):
                                self.samples.append(sample)
                                self.subtentorial_indices.append(len(self.samples)-1)

    def _is_valid_image(self, path):
        return (os.path.isfile(path) and 
                not os.path.isdir(path) and
                not path.startswith('.') and
                path.lower().endswith(self.image_extensions))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                sample = self.samples[idx]
                
                # Load image (handles both DICOM and standard formats)
                if sample['image_path'].lower().endswith('.dcm'):
                    ds = dcmread(sample['image_path'])
                    image = Image.fromarray(ds.pixel_array).convert('RGB')
                else:
                    image = Image.open(sample['image_path']).convert('RGB')
                
                # Apply stronger transforms for subtentorial class
                if sample['task2_label'] == 2:  # Subtentorial
                    transform = self.subtentorial_transform
                else:
                    transform = self.transform
                
                if transform:
                    image = transform(image)
                
                return {
                    'image': image,
                    'task1_label': sample['task1_label'],
                    'task2_label': sample['task2_label']
                }
            except Exception as e:
                print(f"Error loading {sample['image_path']} (attempt {attempt+1}): {str(e)}")
                idx = (idx + 1) % len(self.samples)
        
        raise RuntimeError(f"Failed to load valid sample after {max_attempts} attempts.")
    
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
    transform=train_transform,
    subtentorial_multiplier=2
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(
    dataset, [train_size, val_size]
)
val_dataset.dataset.transform = val_transform

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)

# ================= Training Setup ====================
model = DTViT().to(device)
model = nn.DataParallel(model, device_ids=[1,5])

criterion_task1 = nn.CrossEntropyLoss()
criterion_task2 = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

def save_confusion_matrix(cm, classes, filename, title):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

best_val_acc = 0.0
best_epoch = 0
patience_counter = 0
early_stop_patience = 3

# ================= Training Loop =====================
for epoch in range(1):
    # Training
    model.train()
    train_loss = 0.0
    correct_task1 = 0
    correct_task2 = 0
    total = 0
    train_class_correct = [0, 0, 0]
    train_class_total = [0, 0, 0]
    all_true_task1 = []
    all_pred_task1 = []
    all_true_task2 = []
    all_pred_task2 = []
    
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]"):
        images = batch['image'].to(device)
        labels_task1 = batch['task1_label'].to(device)
        labels_task2 = batch['task2_label'].to(device)
        
        optimizer.zero_grad()
        outputs1, outputs2 = model(images)
        
        loss1 = criterion_task1(outputs1, labels_task1)
        loss2 = criterion_task2(outputs2, labels_task2)
        total_loss = loss1 + loss2
        
        total_loss.backward()
        optimizer.step()
        
        # Task 1 metrics
        train_loss += total_loss.item()
        _, predicted1 = torch.max(outputs1.data, 1)
        correct_task1 += (predicted1 == labels_task1).sum().item()
        
        all_true_task1.extend(labels_task1.cpu().numpy())
        all_pred_task1.extend(predicted1.cpu().numpy())
        
        # Task 2 metrics
        mask = labels_task2 != -1
        _, predicted2 = torch.max(outputs2.data, 1)
        
        # Per-class tracking
        for label in [0, 1, 2]:
            class_mask = (labels_task2 == label) & mask
            train_class_total[label] += class_mask.sum().item()
            train_class_correct[label] += (predicted2[class_mask] == label).sum().item()
        
        correct_task2 += (predicted2[mask] == labels_task2[mask]).sum().item()
        total += labels_task1.size(0)
    
    # Calculate training metrics
    train_acc1 = 100 * correct_task1 / total
    train_acc2 = 100 * correct_task2 / (total - (labels_task2 == -1).sum().item())
    
    # Print training class accuracies
    print(f"\nTraining Class Accuracies:")
    print(f"Lobar: {100*train_class_correct[0]/train_class_total[0]:.2f}% "
          f"| Deep: {100*train_class_correct[1]/train_class_total[1]:.2f}% "
          f"| Subtentorial: {100*train_class_correct[2]/train_class_total[2]:.2f}%")

    # Validation
    model.eval()
    val_loss = 0.0
    val_correct1 = 0
    val_correct2 = 0
    val_total = 0
    val_class_correct = [0, 0, 0]
    val_class_total = [0, 0, 0]
    val_true_task1 = [] 
    val_pred_task1 = []  
    val_true_task2 = [] 
    val_pred_task2 = []   
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
            images = batch['image'].to(device)
            labels_task1 = batch['task1_label'].to(device)
            labels_task2 = batch['task2_label'].to(device)
            
            outputs1, outputs2 = model(images)
            loss1 = criterion_task1(outputs1, labels_task1)
            loss2 = criterion_task2(outputs2, labels_task2)
            total_loss = loss1 + loss2
            
            val_loss += total_loss.item()
            
            # Task 1 metrics
            _, predicted1 = torch.max(outputs1.data, 1)
            val_correct1 += (predicted1 == labels_task1).sum().item()
            
            val_true_task1.extend(labels_task1.cpu().numpy())
            val_pred_task1.extend(predicted1.cpu().numpy())
            
            # Task 2 metrics
            mask = labels_task2 != -1
            _, predicted2 = torch.max(outputs2.data, 1)
            
            # Per-class tracking
            for label in [0, 1, 2]:
                class_mask = (labels_task2 == label) & mask
                val_class_total[label] += class_mask.sum().item()
                val_class_correct[label] += (predicted2[class_mask] == label).sum().item()
            
            val_correct2 += (predicted2[mask] == labels_task2[mask]).sum().item()
            val_total += labels_task1.size(0)
            
            if mask.any():
                val_true_task2.extend(labels_task2[mask].cpu().numpy())
                val_pred_task2.extend(predicted2[mask].cpu().numpy())
    
    # Calculate validation metrics
    val_acc1 = 100 * val_correct1 / val_total
    val_acc2 = 100 * val_correct2 / (val_total - (labels_task2 == -1).sum().item())
    
    if val_acc1 > best_val_acc:
        best_val_acc = val_acc1
        best_epoch = epoch + 1
        torch.save(model.state_dict(), f"best_dtvit_epoch{epoch+1}.pth")
        
        # Save confusion matrices
        cm_task1 = confusion_matrix(val_true_task1, val_pred_task1, labels=[0, 1])
        save_confusion_matrix(cm_task1, 
                            ['Normal', 'Hemorrhage'], 
                            f'best_task1_cm_epoch{best_epoch}.png',
                            'Hemorrhage Detection Confusion Matrix')
        
        if len(val_true_task2) > 0:
            cm_task2 = confusion_matrix(val_true_task2, val_pred_task2, labels=[0, 1, 2])
            save_confusion_matrix(cm_task2,
                                ['Lobar', 'Deep', 'Subtentorial'],
                                f'best_task2_cm_epoch{best_epoch}.png',
                                'Hemorrhage Subtype Confusion Matrix')
    
    # Print validation class accuracies
    print(f"\nValidation Class Accuracies:")
    print(f"Lobar: {100*val_class_correct[0]/val_class_total[0]:.2f}% "
          f"| Deep: {100*val_class_correct[1]/val_class_total[1]:.2f}% "
          f"| Subtentorial: {100*val_class_correct[2]/val_class_total[2]:.2f}%")
    
    # Print epoch summary
    print(f"\nEpoch {epoch+1} Summary:")
    print(f"Train Loss: {train_loss/len(train_loader):.4f} | "
          f"Train Acc1: {train_acc1:.2f}% | Train Acc2: {train_acc2:.2f}%")
    print(f"Val Loss: {val_loss/len(val_loader):.4f} | "
          f"Val Acc1: {val_acc1:.2f}% | Val Acc2: {val_acc2:.2f}%")
    print("="*80)

print("\n\n=== Training Complete ===")
print(f"Best model found at epoch {best_epoch} with validation accuracy: {best_val_acc:.2f}%")
print(f"Confusion matrices saved as:")
print(f"- best_task1_cm_epoch{best_epoch}.png")
print(f"- best_task2_cm_epoch{best_epoch}.png (if applicable)")