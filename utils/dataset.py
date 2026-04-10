import os
import cv2
import torch
from torch.utils.data import Dataset

class MedicalDeblurDataset(Dataset):
    def __init__(self, root_dir, split):
        self.blur_dir = os.path.join(root_dir, split, "blur")
        self.sharp_dir = os.path.join(root_dir, split, "sharp")

        self.images = [
            img for img in os.listdir(self.blur_dir)
            if os.path.exists(os.path.join(self.sharp_dir, img))
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        blur_path = os.path.join(self.blur_dir, img_name)
        sharp_path = os.path.join(self.sharp_dir, img_name)

        blur = cv2.imread(blur_path, cv2.IMREAD_GRAYSCALE)
        sharp = cv2.imread(sharp_path, cv2.IMREAD_GRAYSCALE)

        if blur is None or sharp is None:
            return self.__getitem__((idx + 1) % len(self.images))

    # resize
        blur = cv2.resize(blur, (128, 128))
        sharp = cv2.resize(sharp, (128, 128))

    # normalize to [0,1]
        blur = blur / 255.0
        sharp = sharp / 255.0
    
        # convert to tensor
        blur = torch.from_numpy(blur).unsqueeze(0).float()
        sharp = torch.from_numpy(sharp).unsqueeze(0).float()
    
        # 🔥 Normalize to [-1,1]
        blur = (blur - 0.5) / 0.5
        sharp = (sharp - 0.5) / 0.5
    
        return blur, sharp
