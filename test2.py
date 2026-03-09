
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision
from torchvision import transforms




test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=torchvision.transforms.ToTensor(), download=False)

dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True)

image = transforms.ToPILImage()(dataloader.dataset[0][0])
image.show()