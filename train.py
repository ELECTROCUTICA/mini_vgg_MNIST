import torch
import torchvision
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from variables import *

from model2 import *

T1 = transforms.Compose([
    transforms.RandomRotation(12),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=T1, download=True)

test_dataset = torchvision.datasets.MNIST(root='./data', train=False,
                                          transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]), download=True)

train_dataset_length = len(train_dataset)
test_dataset_length = len(test_dataset)

print(f"测试集长度：{train_dataset_length}")
print(f"训练集长度：{test_dataset_length}")

train_dataset_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataset_loader = DataLoader(test_dataset, batch_size=64, shuffle=True)

nn1 = Lite_nn()
nn1 = nn1.cuda()

loss_fn = nn.CrossEntropyLoss()
loss_fn = loss_fn.cuda()

optimizer = optim.Adam(params=nn1.parameters(), lr=learning_rate)       #Adam优化器

# 记录训练次数
total_train_step = 0
# 记录测试次数
total_test_step = 0

writer = SummaryWriter("logs")
for i in range(epochs):
    print(f"------------------------第{i + 1}轮训练------------------------")

    nn1.train()
    for data in train_dataset_loader:
        (imgs, targets) = data
        imgs = imgs.cuda()
        targets = targets.cuda()

        output = nn1(imgs)
        result_loss = loss_fn(output, targets)

        optimizer.zero_grad()
        result_loss.backward()
        optimizer.step()
        total_train_step += 1

        if total_train_step % 200 == 0:
            print(f"训练次数{total_train_step}，损失值{result_loss.item()}")
            writer.add_scalar("train_loss", result_loss.item(), total_train_step)

    total_test_loss = 0
    total_accuracy = 0
    nn1.eval()
    with torch.no_grad():
        for data in test_dataset_loader:
            (imgs, targets) = data
            imgs = imgs.cuda()
            targets = targets.cuda()

            output = nn1(imgs)

            result_loss = loss_fn(output, targets)
            total_test_loss += result_loss.item()

            accuracy = (output.argmax(1) == targets).sum()
            total_accuracy += accuracy.item()

    #print(f"测试集上的loss：{total_test_loss}")
    print(f"测试集上的正确率：{total_accuracy / test_dataset_length}")
    #writer.add_scalar("test_loss", total_test_loss, total_test_step)
    writer.add_scalar("test_acc", total_accuracy / test_dataset_length, total_test_step)

    total_test_step += 1

    torch.save(nn1, f"./save_models/lite_nn{total_test_step}.pth")
    #torch.save(nn1.state_dict(), f"./save_models/nn{total_test_step}.pth")

writer.close()



