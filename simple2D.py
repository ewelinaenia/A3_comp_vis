import os
import random
import pandas as pd
from tqdm import tqdm
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import argparse
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau


def load_all_classes(train_csv, val_csv):

    train_rows = pd.read_csv(train_csv, header=None)[0].tolist()
    val_rows = pd.read_csv(val_csv, header=None)[0].tolist()

    label_words = []
    for row in train_rows + val_rows:
        label_words.append(row.split(';')[1])

    classes = sorted(list(set(label_words)))
    return classes


class Jester(Dataset):
    def __init__(self, csv_file, video_dir, transform=None, num_frames=16, classes=None):
        """
        Initialize the Jester dataset (for the data used - 20% of an entire dataset).

        Args:
        :param csv_file: path to the CSV file containing video names and labels
        :param video_dir: folder with used video files
        :param transform: transformations made to each frame (optional)
        :param num_frames: number of frames sampled from each video
        """

        self.video_dir = video_dir
        self.transform = transform
        self.num_frames = num_frames

        self.data = pd.read_csv(csv_file, header=None) # load into pandas dataframe
        self.element_list = self.data[0].tolist() # extract the names of videos

        self.filenames = []
        self.labels_words = []

        for element in self.element_list:
            e_list = element.split(';')
            self.filenames.append(e_list[0])
            self.labels_words.append(e_list[1])

        matching = [(filename, label) for filename, label in zip(self.filenames, self.labels_words) if os.path.isdir(os.path.join(self.video_dir, filename))]
        existing = random.sample(matching, k=5000)
        self.filenames = [element[0] for element in existing]
        self.labels_words = [element[1] for element in existing]

        # # Build label->index mapping
        # Use externally provided global class list
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = [self.class_to_idx[lbl] for lbl in self.labels_words]

    def __len__(self):
        """
        Return the number of videos in the used dataset.

        Returns:
            int: Number of images in the dataset.
        """
        return len(self.filenames)

    def __getitem__(self, idx):
        """
        Return a single video file and its corresponding label when given an index.

        Args:
            idx (int): Index of the video to retrieve.

        Returns:
            tuple: Tuple containing the video and its label.
        """

        video_name = self.filenames[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        folder_path = os.path.join(self.video_dir, video_name)

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Video not found: {folder_path}")

        # List all JPG frames in the folder
        frame_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.jpg')])
        if len(frame_files) == 0:
            raise ValueError(f"No frames found in folder: {folder_path}")

        # Sample frames evenly (or randomly pick one)
        frame_indices = torch.linspace(0, len(frame_files) - 1, self.num_frames).long()
        frames = []
        for i in frame_indices:
            img_path = os.path.join(folder_path, frame_files[i])
            img = Image.open(img_path).convert('RGB')

            if self.transform:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
            frames.append(img)

        # Stack frames into a tensor: (num_frames, C, H, W)
        # video_tensor = torch.stack(frames)
        frame = random.choice(frames)
        return frame, label

    def read_video(self, video_path):
        """
        Load video frames and sample a fixed number of frames evenly.

        Args:
            video_path (str): Path to the video file.

        Returns:
            frames (list of torch.Tensor): List of sampled frames.
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Compute indices of frames to sample evenly
        frame_indices = torch.linspace(0, total_frames-1, self.num_frames).long()

        frames = []
        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if i in frame_indices:
                # Convert BGR (OpenCV) to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Convert to PIL image for torchvision transforms
                frame = Image.fromarray(frame)
                # Convert to tensor and normalize if no transform is provided
                if self.transform is None:
                    frame = transforms.ToTensor()(frame)
                frames.append(frame)

        cap.release()
        return frames


class MyConv(nn.Module):
    def __init__(self, num_classes=27, in_channels=3):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)  # adding batch normalization to speed up training
        self.pool1 = nn.MaxPool2d(2, 2)  # reducing height and width by 2

        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(4, 4)  # reducing complexity even more to speed up training

        self.fc1 = nn.Linear(64 * 8 * 8, 256)  # first fully connected layer
        # self.fc2 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(256, num_classes)  # mapping to number of classes to make classification possible

        self.dropout = nn.Dropout(0.3)  # dropping 30% of neuron outputs to avoid overfitting

    def forward(self, x, return_intermediate=False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)  # introducing non-linearity
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = torch.relu(x)
        x = self.pool3(x)

        x = x.view(x.size(0), -1)  # flattening the vector before linear layers

        x = torch.relu(self.fc1(x))
        x = self.dropout(x)  # regularizing to prevent overfitting on training data
        # x = torch.relu(self.fc2(x))
        # x = self.dropout(x)
        # x = self.fc3(x)
        x = self.fc2(x)

        return x


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate the CNN classifier on the validation set.

    Args:
        model (CNN): CNN classifier to evaluate.
        test_loader (torch.utils.data.DataLoader): Data loader for the test set.
        criterion (callable): Loss function to use for evaluation.
        device (torch.device): Device to use for evaluation.

    Returns:
        float: Average loss on the test set.
        float: Accuracy on the test set.
    """
    model.eval()  # Set model to evaluation mode

    with torch.no_grad():
        total_loss = 0.0
        num_correct = 0
        num_samples = 0

        for inputs, labels in test_loader:
            # Move inputs and labels to device
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Compute the logits and loss
            logits = model(inputs)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            # Compute the accuracy
            _, predictions = torch.max(logits, dim=1)
            num_correct += (predictions == labels).sum().item()
            num_samples += len(inputs)

    # Evaluate the model on the validation set
    avg_loss = total_loss / len(test_loader)
    accuracy = num_correct / num_samples

    return avg_loss, accuracy

def train(model, train_loader, val_loader, optimizer, criterion, device, num_epochs, scheduler):
    """
    Train the CNN classifer on the training set and evaluate it on the validation set every epoch.
    """
    # Place the model on device
    os.makedirs('check_points', exist_ok=True)  # create folder if it doesn't exist
    model = model.to(device)
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        with tqdm(total=len(train_loader),
                  desc=f'Epoch {epoch + 1}/{num_epochs}',
                  position=0,
                  leave=True) as pbar:
            for inputs, labels in train_loader:
                # Move inputs and labels to device
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Compute the logits and loss
                logits = model(inputs)

                # Update training
                loss = criterion(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Update the progress bar
                pbar.update(1)
                pbar.set_postfix(loss=loss.item())

            avg_loss, accuracy = evaluate(model, val_loader, criterion, device)
            print(f'Validation set: Average loss = {avg_loss:.4f}, Accuracy = {accuracy:.4f}')
            scheduler.step(avg_loss)  # reducing learning rate when necessary to avoid plateauing

            # Save checkpoint
            checkpoint_file = os.path.join('check_points', f'epoch_{epoch + 1}_loss_{avg_loss:.4f}_acc_{accuracy:.4f}.ckpt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss
            }, checkpoint_file)
            print(f"Saved checkpoint: {checkpoint_file}")


def main(args):

    # Normalization values for pretrained ImageNet
    image_net_mean = torch.Tensor([0.485, 0.456, 0.406])
    image_net_std = torch.Tensor([0.229, 0.224, 0.225])

    # Transforms for train and validation
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        # transforms.RandomHorizontalFlip(),
        # transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(image_net_mean, image_net_std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(image_net_mean, image_net_std)
    ])

    # Paths to CSV and video directory
    csv_train_file = 'data/jester-v1-small-train.csv'
    csv_val_file = 'data/jester-v1-validation.csv'
    video_dir = 'data/small-20bn-jester-v1'  # folder with videos

    # # Create datasets
    # train_dataset = Jester(csv_file=csv_train_file, video_dir=video_dir, transform=train_transform)
    # val_dataset = Jester(csv_file=csv_val_file, video_dir=video_dir, transform=val_transform)

    # Load a GLOBAL list of all classes (train + val)
    classes = load_all_classes(csv_train_file, csv_val_file)
    print("Total classes:", len(classes))

    # Create datasets with shared label mapping
    train_dataset = Jester(csv_file=csv_train_file, video_dir=video_dir,
                           transform=train_transform, classes=classes)

    val_dataset = Jester(csv_file=csv_val_file, video_dir=video_dir,
                         transform=val_transform, classes=classes)

    print("Number of training samples:", len(train_dataset))

    # Check a single sample
    img, label = train_dataset[0]
    print("Single image shape:", img.shape)
    print("Label:", label)

    # DataLoaders
    batch_size = 32
    num_workers = 4
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # Model
    model = MyConv(num_classes=len(set(train_dataset.labels)))  # number of classes from labels

    # use pre-trained weights
    # checkpoint = torch.load('check_points/epoch_3_loss_3.2859_acc_0.1010.ckpt')
    # model.load_state_dict(checkpoint['model_state_dict'])

    # Optimizer and scheduler
    learning_rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Train or test
    if not args.test:
        train(model, train_loader, val_loader, optimizer, criterion, device, num_epochs=40, scheduler=scheduler)
        torch.save({'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()}, 'model.ckpt')
    else:
        # No separate test set in your case, using validation as test
        preds = []
        model.load_state_dict(torch.load(args.checkpoint)['model_state_dict'])
        model.to(device)
        model.eval()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--checkpoint', default='model.ckpt')
    args = parser.parse_args()
    main(args)