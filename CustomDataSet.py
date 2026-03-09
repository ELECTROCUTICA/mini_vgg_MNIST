import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class CustomDataSet(Dataset):

    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.img_path = os.listdir(self.root_dir)

    def __getitem__(self, index):
        img_name = self.img_path[index]
        img_item_path = os.path.join(self.root_dir, img_name)
        img = Image.open(img_item_path)
        return img

    def __len__(self):
        # 返回图像的数量
        return len(self.img_path)
