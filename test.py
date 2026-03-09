

import torch
from torch import nn
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from model import *
from CustomDataSet import CustomDataSet
import torch.nn.functional as F


image_folder = "./test_images"

dataset = CustomDataSet(image_folder)
data = DataLoader(dataset, batch_size=64, shuffle=False)



#image_path = "./test_images/4.png"
#image = Image.open(image_path)

image = dataset.__getitem__(2)

transform = transforms.Compose(
    [transforms.Resize((28, 28)),
     transforms.Grayscale(num_output_channels=1),
     transforms.ToTensor(),
     transforms.Lambda(lambda x: 1.0 - x),          #黑白翻转
     transforms.Normalize((0.1307,), (0.3081,))
     ])

image = transform(image)

# 测试transform之后的图片
img = transforms.ToPILImage()(image)
img.show()

image = torch.reshape(image, (1, 1, 28, 28))


model = torch.load("./save_models/lite_nn30.pth", weights_only=False, map_location="cpu")

model.eval()
with torch.no_grad():
    output = model(image)

#输出简单结果
print(f"预测结果为：{output.argmax(1)}")

p = F.softmax(output, dim=1)
max_p = torch.max(p)
predicted_index = torch.argmax(p, dim=1)

# 获取预测结果
predicted_digit = predicted_index.item()
confidence = max_p.item() * 100


for i, prob in enumerate(p.squeeze()):
    print(f"  数字 {i}: {prob.item()*100:.2f}%")



