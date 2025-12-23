import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet50, ResNet50_Weights
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# -------------------------
# 1. Configurations
# -------------------------
data_dir = r"D:\kaggle_datasets\dataset"   # folder with train/val/test subfolders
batch_size = 32
num_epochs = 20
learning_rate = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "resnet_pneumonia.pth"

# -------------------------
# 2. Transforms
# -------------------------
train_transform = transforms.Compose([
    # --- Geometric Augmentations ---
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
     # --- Intensity/Filter Augmentations ---
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomApply([transforms.RandomAutocontrast()], p=0.3),
    transforms.RandomApply([transforms.RandomEqualize()], p=0.3),
    transforms.RandomApply([transforms.RandomAdjustSharpness(2)], p=0.3),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),

    # --- Convert + Normalize ---
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# -------------------------
# 3. Load datasets
# -------------------------
train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_transform)
val_dataset   = datasets.ImageFolder(root=f"{data_dir}/val", transform=val_test_transform)
test_dataset  = datasets.ImageFolder(root=f"{data_dir}/test", transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -------------------------
# 4. Model setup
# -------------------------
def build_model():
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    num_features = model.fc.in_features
    #model.fc = nn.Sequential(
        #nn.Dropout(0.5),             # Dropout to reduce overfitting
        #nn.Linear(num_features, 2)   # Normal vs Pneumonia
    #)
    model.fc = nn.Linear(num_features, 2)  # 2 classes: NORMAL, PNEUMONIA
    return model.to(device)

model = build_model()
# ---- Class weights (from your dataset split) ----
train_counts = torch.tensor([1181, 3110], dtype=torch.float)  # [Normal, Pneumonia]
class_weights = (train_counts.sum() / train_counts)           # inverse freq
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

#criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

# -------------------------
# 5. Training function
# -------------------------
def train_model(model, train_loader, val_loader, num_epochs):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    global optimizer

    best_val_loss = float("inf")
    best_model_wts = None
    patience = 5   # stop if val loss doesn’t improve for 3 epochs
    patience_counter = 0
    unfrozen = False
        # add scheduler here (after optimizer is defined outside)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                           factor=0.1, patience=2)

    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = 100 * correct / total

        # ---- Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_dataset)
        val_acc = 100 * val_correct / val_total

        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # -------------------------
        #  Early stopping + saving
        # -------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = model.state_dict()
            patience_counter = 0

            if not unfrozen:
                torch.save(best_model_wts, "best_frozen.pth")
                print("💾 Saved best model (frozen backbone).")
            elif epoch < 13:
                torch.save(best_model_wts, "best_finetuned_layer4.pth")
                print("💾 Saved best model (fine-tuned layer4).")
            else:
                torch.save(best_model_wts, "best_finetuned_layer3.pth")
                print("💾 Saved best model (fine-tuned layer3+layer4).")

        else:
            patience_counter += 1
            if patience_counter >= patience:
                if not unfrozen:
                    print("⏸ Early stopping triggered (frozen phase).")
                    break
                else:
                    print("⏸ Early stopping triggered (fine-tuning phase).")
                    break

        # -------------------------
        #  Unfreeze last block
        # -------------------------
        if epoch == 5 and not unfrozen:
            print("🔓 Unfreezing last layers for fine-tuning...")
            for name, param in model.named_parameters():
                if "layer4" in name or "fc" in name:
                    param.requires_grad = True
            
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                                   factor=0.1, patience=2)
            unfrozen = True

            # Reset patience for fine-tuning phase
            best_val_loss = float("inf")
            patience_counter = 0
            
                # Unfreeze one more layer (layer3)
        
        if epoch == 12:   # you can change this epoch number
            print("🔓 Further unfreezing layer3 for deeper fine-tuning...")
            for name, param in model.named_parameters():
                if "layer3" in name:   # unfreeze entire layer3
                    param.requires_grad = True
            
            # re-define optimizer with now more trainable params
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                                   lr=5e-5, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                                   factor=0.1, patience=2)

            # Reset patience again for this fine-tuning phase
            best_val_loss = float("inf")
            patience_counter = 0 

        scheduler.step(val_loss)
    return train_losses, val_losses, train_accs, val_accs

# -------------------------
# 6. Evaluation function
# -------------------------
def evaluate(model, loader, name="Dataset"):
    model.eval()
    correct, total = 0, 0
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)   # <<< add this
            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = 100 * correct / total
    avg_loss = total_loss / total
    print(f"{name} Loss: {avg_loss:.4f}, {name} Accuracy: {acc:.2f}%")
    return avg_loss, acc, all_labels, all_preds

# -------------------------
# 7. Train or Load
# -------------------------
do_training = True   # <<< change to False if you only want to load & evaluate

if do_training:
    # Train
    train_losses, val_losses, train_accs, val_accs = train_model(model, train_loader, val_loader, num_epochs)

    # Save trained model
    torch.save(model.state_dict(), model_path)
    print("Model saved at", model_path)

    # Plot losses
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend(); plt.show()

    # Plot accuracies
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend(); plt.show()
    try:
        model.load_state_dict(torch.load("best_finetuned.pth"))
        print("Loaded best fine-tuned model ✅")
    except FileNotFoundError:
        model.load_state_dict(torch.load("best_frozen.pth"))
        print("Loaded best frozen model ✅")

else:
    # Load model for evaluation only
    model = build_model()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print("Model loaded from", model_path)

# -------------------------
# 8. Final evaluation
# -------------------------
val_loss, val_acc, val_labels, val_preds = evaluate(model, val_loader, "Validation")
test_loss, test_acc, test_labels, test_preds = evaluate(model, test_loader, "Test")

plt.figure()
plt.bar(["Validation", "Test"], [val_loss, test_loss])
plt.ylabel("Loss")
plt.title("Final Loss")
plt.show()

plt.figure()
plt.bar(["Validation", "Test"], [val_acc, test_acc])
plt.ylabel("Accuracy (%)")
plt.title("Final Accuracy")
plt.show()
# Confusion matrix for Test set
cm = confusion_matrix(test_labels, test_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=train_dataset.classes)
disp.plot(cmap="Blues")
plt.show()


print("\nClassification Report (Validation):")
print(classification_report(val_labels, val_preds, target_names=train_dataset.classes, digits=3))

print("\nClassification Report (Test):")
print(classification_report(test_labels, test_preds, target_names=train_dataset.classes, digits=3))
