import os
import glob
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class LeapGestRecogDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with all the subjects (00, 01, 02...).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # There are 10 gestures, we extract the gesture name to map it to an integer class.
        self.classes = [
            "01_palm", "02_l", "03_fist", "04_fist_moved", 
            "05_thumb", "06_index", "07_ok", "08_palm_moved", 
            "09_c", "10_down"
        ]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Traverse dataset hierarchy: root_dir -> Subject(00-09) -> Gesture -> images
        subject_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        
        for subject in subject_dirs:
            subject_path = os.path.join(root_dir, subject)
            gesture_dirs = [d for d in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, d))]
            
            for gesture in gesture_dirs:
                if gesture in self.class_to_idx:
                    label = self.class_to_idx[gesture]
                    gesture_path = os.path.join(subject_path, gesture)
                    
                    # Get all image paths in this gesture directory
                    images = glob.glob(os.path.join(gesture_path, "*.png"))
                    self.image_paths.extend(images)
                    self.labels.extend([label] * len(images))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L') # Convert to grayscale
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms():
    """Returns standard transformations for the dataset images."""
    return transforms.Compose([
        transforms.Resize((120, 320)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]) # Grayscale normalization
    ])
