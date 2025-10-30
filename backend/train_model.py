"""
Training script for Deepfake Detection Model
Uses images from test_outputs_batch folder
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import sys
from sklearn.model_selection import train_test_split
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DeepfakeDataset(Dataset):
    """Custom dataset for deepfake detection"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def load_dataset(data_dir):
    """Load images from test_outputs_batch folder"""
    print("\n[1] Loading Dataset...")
    
    fake_dir = os.path.join(data_dir, 'fake')
    real_dir = os.path.join(data_dir, 'real')
    
    image_paths = []
    labels = []
    
    # Load fake images (label = 1)
    if os.path.exists(fake_dir):
        fake_files = [f for f in os.listdir(fake_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
        for filename in fake_files:
            image_paths.append(os.path.join(fake_dir, filename))
            labels.append(1)  # 1 = FAKE
        print(f"    Loaded {len(fake_files)} FAKE images")
    
    # Load real images (label = 0)
    if os.path.exists(real_dir):
        real_files = [f for f in os.listdir(real_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
        for filename in real_files:
            image_paths.append(os.path.join(real_dir, filename))
            labels.append(0)  # 0 = REAL
        print(f"    Loaded {len(real_files)} REAL images")
    
    print(f"    Total images: {len(image_paths)}")
    
    return image_paths, labels


def create_model(num_classes=2):
    """Create EfficientNet-B4 model"""
    model = models.efficientnet_b4(pretrained=True)
    
    # Modify the classifier for binary classification
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, num_classes)
    
    return model


def train_model(data_dir, num_epochs=50, batch_size=4, learning_rate=0.001):
    """Train the deepfake detection model"""
    
    print("\n" + "=" * 80)
    print("  DEEPFAKE DETECTION MODEL TRAINING")
    print("=" * 80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[0] Using device: {device}")
    
    # Load dataset
    image_paths, labels = load_dataset(data_dir)
    
    if len(image_paths) == 0:
        print("ERROR: No images found in dataset!")
        return
    
    # Check class balance
    num_fake = sum(labels)
    num_real = len(labels) - num_fake
    print(f"\n[2] Class Distribution:")
    print(f"    REAL: {num_real} images ({num_real/len(labels)*100:.1f}%)")
    print(f"    FAKE: {num_fake} images ({num_fake/len(labels)*100:.1f}%)")
    
    # Split dataset (80% train, 20% validation)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\n[3] Dataset Split:")
    print(f"    Training samples: {len(train_paths)}")
    print(f"    Validation samples: {len(val_paths)}")
    
    # Define data augmentation and preprocessing
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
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
    
    # Create datasets
    train_dataset = DeepfakeDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = DeepfakeDataset(val_paths, val_labels, transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"\n[4] Creating Model...")
    model = create_model(num_classes=2)
    model = model.to(device)
    print("    ✓ EfficientNet-B4 model created")
    
    # Define loss function with class weights for imbalanced data
    class_weights = torch.tensor([num_fake/len(labels), num_real/len(labels)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    print(f"\n[5] Training Configuration:")
    print(f"    Epochs: {num_epochs}")
    print(f"    Batch size: {batch_size}")
    print(f"    Learning rate: {learning_rate}")
    print(f"    Loss function: CrossEntropyLoss with class weights")
    print(f"    Optimizer: Adam")
    
    # Training loop
    print(f"\n[6] Starting Training...")
    print("=" * 80)
    
    best_val_acc = 0.0
    best_model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'best_model_new.pth')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 40)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels_batch in train_loader:
            images = images.to(device)
            labels_batch = labels_batch.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels_batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels_batch.size(0)
            train_correct += (predicted == labels_batch).sum().item()
        
        train_accuracy = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_real_correct = 0
        val_real_total = 0
        val_fake_correct = 0
        val_fake_total = 0
        
        with torch.no_grad():
            for images, labels_batch in val_loader:
                images = images.to(device)
                labels_batch = labels_batch.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels_batch)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels_batch.size(0)
                val_correct += (predicted == labels_batch).sum().item()
                
                # Per-class accuracy
                for i in range(len(labels_batch)):
                    if labels_batch[i] == 0:  # REAL
                        val_real_total += 1
                        if predicted[i] == labels_batch[i]:
                            val_real_correct += 1
                    else:  # FAKE
                        val_fake_total += 1
                        if predicted[i] == labels_batch[i]:
                            val_fake_correct += 1
        
        val_accuracy = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        val_real_acc = 100 * val_real_correct / val_real_total if val_real_total > 0 else 0
        val_fake_acc = 100 * val_fake_correct / val_fake_total if val_fake_total > 0 else 0
        
        # Print epoch results
        print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}%")
        print(f"Val Loss:   {avg_val_loss:.4f} | Val Acc:   {val_accuracy:.2f}%")
        print(f"Val REAL Acc: {val_real_acc:.2f}% | Val FAKE Acc: {val_fake_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_accuracy,
                'val_loss': avg_val_loss
            }, best_model_path)
            print(f"✓ Saved new best model (Val Acc: {val_accuracy:.2f}%)")
    
    print("\n" + "=" * 80)
    print("  TRAINING COMPLETE")
    print("=" * 80)
    print(f"\n✓ Best validation accuracy: {best_val_acc:.2f}%")
    print(f"✓ Best model saved to: {best_model_path}")
    print(f"\nTo use the new model, rename it to 'best_model.pth'")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Configuration
    data_dir = os.path.join(os.path.dirname(__file__), 'test_outputs_batch')
    
    # Train the model
    train_model(
        data_dir=data_dir,
        num_epochs=50,      # Number of training epochs
        batch_size=4,       # Small batch size for small dataset
        learning_rate=0.001 # Learning rate
    )
