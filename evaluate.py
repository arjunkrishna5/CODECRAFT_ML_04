import os
import torch
from torch.utils.data import DataLoader
from dataset import LeapGestRecogDataset, get_transforms
from model import GestureCNN
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

def evaluate(data_dir, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading dataset...")
    full_dataset = LeapGestRecogDataset(data_dir, transform=get_transforms())
    
    num_workers = 0 if os.name == 'nt' else 4
    test_loader = DataLoader(full_dataset, batch_size=64, shuffle=False, num_workers=num_workers)

    model = GestureCNN(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    print("Evaluating...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    print("\\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=full_dataset.classes))

    cm = confusion_matrix(all_targets, all_preds)
    print("\\nConfusion Matrix:")
    print(cm)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the testing dataset root directory')
    parser.add_argument('--model_path', type=str, default='best_model.pth', help='Path to the trained model weights')
    args = parser.parse_args()
    
    evaluate(args.data_dir, args.model_path)
