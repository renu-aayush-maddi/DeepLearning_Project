
import torch
import torch.nn as nn
import torch.optim as optim
from preprocessing import load_data
from classification_model import DeepANN
import matplotlib.pyplot as plt
import numpy as np
import preprocessing as pre

# def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
#     model.to(device)
#     for epoch in range(num_epochs):
#         model.train()
#         running_loss = 0.0
#         for inputs, labels in train_loader:
#             inputs, labels = inputs.to(device), labels.to(device)
#             optimizer.zero_grad()
#             outputs = model(inputs)
#             loss = criterion(outputs, labels)
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()
#
#         print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
    model.to(device)
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        # Training loop
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            # Accuracy for training set
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        train_accuracy = correct_train / total_train

        # Validation loop
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()

                # Accuracy for validation set
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        val_accuracy = correct_val / total_val

        # Print epoch summary
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Training Loss: {running_loss/len(train_loader):.4f} | Accuracy: {train_accuracy*100:.2f}%")
        print(f"  Validation Loss: {running_val_loss/len(val_loader):.4f} | Accuracy: {val_accuracy*100:.2f}%")


def visualize_predictions(model, data_loader, classes, device, num_samples=5):
    model.eval()
    data_itr = iter(data_loader)
    images, labels = next(data_itr)
    images, labels = images.to(device), labels.to(device)

    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

    images = images.cpu().numpy().transpose(0, 2, 3, 1)
    images = (images * 0.5) + 0.5

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(np.clip(images[i], 0, 1))
        axes[i].set_title(
            f"True: {classes[labels[i].item()]}\nPred: {classes[preds[i].item()]}",
            color="green" if labels[i] == preds[i] else "red"
        )
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = "data"  # Replace with your data directory
    train_loader, val_loader, classes = load_data(data_dir=data_dir, batchsize=32, augmentation=True)

    model = DeepANN(input_size=128*128*3, num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    pre.visualize_data(train_loader, classes, num_samples=6)


    train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10)

    visualize_predictions(model, val_loader, classes, device=device, num_samples=6)

if __name__ == "__main__":
    main()




