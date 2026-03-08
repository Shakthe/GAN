import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class ImageDataset(Dataset):

    def __init__(self, data_path, image_size):

        self.image_paths = []

        for file in os.listdir(data_path):
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                self.image_paths.append(os.path.join(data_path, file))

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        image = self.transform(image)

        return image


def get_loader(data_path, image_size, batch_size):

    dataset = ImageDataset(data_path, image_size)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    return loader