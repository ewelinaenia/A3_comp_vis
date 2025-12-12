import os
import random
import pandas as pd
from tqdm import tqdm
from PIL import Image
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def load_classes(csv_train, csv_val):
    df_train = pd.read_csv(csv_train, header=None)
    df_val = pd.read_csv(csv_val, header=None)

    labels_train = [x.split(";")[1] for x in df_train[0]]
    labels_val = [x.split(";")[1] for x in df_val[0]]

    all_labels = sorted(list(set(labels_train + labels_val)))
    return all_labels


class Jester(Dataset):
    def __init__(self, csv_file, video_dir, transform=None, num_frames=16, classes=None):
        """
        Jester dataset with class-balanced sampling.

        Args:
            csv_file (str): Path to CSV file with video names and labels.
            video_dir (str): Path to folder with video subfolders.
            transform (callable, optional): Transformations applied to each frame.
            num_frames (int): Number of frames to sample per video.
            classes (list, optional): Global list of classes to ensure consistent label mapping.
        """
        self.video_dir = video_dir
        self.transform = transform
        self.num_frames = num_frames

        # Load CSV
        self.data = pd.read_csv(csv_file, header=None)
        elements = self.data[0].tolist()

        # Extract filenames and labels
        filenames, labels_words = [], []
        for e in elements:
            name, label = e.split(";")
            filenames.append(name)
            labels_words.append(label)

        # Keep only folders that exist
        matching = [(f, l) for f, l in zip(filenames, labels_words)
                    if os.path.isdir(os.path.join(video_dir, f))]

        # ---- class-balanced sampling ----
        random.seed(42)  # fixed seed for reproducibility
        from collections import defaultdict
        class_to_files = defaultdict(list)
        for f, l in matching:
            class_to_files[l].append(f)

        n_classes = len(classes)
        per_class = 5000 // n_classes  # number of videos per class
        selected_files = []

        for label in classes:
            files = class_to_files[label]
            if len(files) <= per_class:
                selected_files.extend([(f, label) for f in files])
            else:
                selected_files.extend([(f, label) for f in random.sample(files, per_class)])

        # Save final filenames and labels
        self.filenames = [x[0] for x in selected_files]
        self.labels_words = [x[1] for x in selected_files]

        # Use global class list for consistent label mapping
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.labels = [self.class_to_idx[l] for l in self.labels_words]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        folder = os.path.join(self.video_dir, self.filenames[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        frame_files = sorted([f for f in os.listdir(folder) if f.endswith(".jpg")])
        if len(frame_files) == 0:
            raise ValueError("No frames found")

        # sample NUM_FRAMES evenly
        indices = torch.linspace(0, len(frame_files)-1, self.num_frames).long()

        frames = []
        for i in indices:
            img = Image.open(os.path.join(folder, frame_files[i])).convert("RGB")
            img = self.transform(img)
            frames.append(img)

        # (T, C, H, W)
        video = torch.stack(frames)
        return video, label


class FrameCNN(nn.Module):
    def __init__(self, feature_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.fc = nn.Linear(128, feature_dim)

    def forward(self, x):
        # x: (B*T, C, H, W)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)   # (B*T, feature_dim)


class VideoModel(nn.Module):
    def __init__(self, num_classes, num_frames=16, feature_dim=128):
        super().__init__()

        self.num_frames = num_frames
        self.feature_dim = feature_dim

        self.frame_cnn = FrameCNN(feature_dim)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(feature_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        x = x.reshape(B*T, C, H, W)
        features = self.frame_cnn(x)          # (B*T, D)

        features = features.reshape(B, T, self.feature_dim)
        features = features.permute(0, 2, 1)  # (B, D, T)

        x = self.temporal_conv(features)       # (B, 256, T)

        x = x.mean(dim=2)  # global average over time → (B, 256)
        return self.classifier(x)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += len(labels)

    return total_loss / len(loader), correct / total


def train(model, train_loader, val_loader, optimizer, criterion, device, num_epochs):
    for epoch in range(num_epochs):

        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for videos, labels in pbar:
            videos, labels = videos.to(device), labels.to(device)

            outputs = model(videos)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix(loss=loss.item())

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Validation: loss={val_loss:.4f}, acc={val_acc:.4f}")

        torch.save(model.state_dict(), f"checkpoint_epoch{epoch+1}.pt")
        print("Saved checkpoint")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--checkpoint", default="checkpoint_epoch1.pt")
    args = parser.parse_args()

    NUM_FRAMES = 30

    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])

    ALL_CLASSES = load_classes(
        "data/jester-v1-small-train.csv",
        "data/jester-v1-validation.csv"
    )

    train_ds = Jester("data/jester-v1-small-train.csv",
                      "data/small-20bn-jester-v1",
                      transform, num_frames=NUM_FRAMES,
                      classes=ALL_CLASSES)

    # Check class distribution
    from collections import Counter
    print("Train class distribution:", Counter(train_ds.labels_words))

    val_ds = Jester("data/jester-v1-validation.csv",
                    "data/small-20bn-jester-v1",
                    transform, num_frames=NUM_FRAMES,
                    classes=ALL_CLASSES)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VideoModel(num_classes=len(ALL_CLASSES),
                       num_frames=NUM_FRAMES).to(device)

    if args.test:
        model.load_state_dict(torch.load(args.checkpoint))
        model.eval()
        print("Loaded checkpoint")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train(model, train_loader, val_loader, optimizer, criterion, device, num_epochs=15)


if __name__ == "__main__":
    main()
