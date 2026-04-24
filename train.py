import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import PrunableNet
from utils import sparsity_loss, calculate_sparsity, evaluate
import config


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=config.BATCH_SIZE, shuffle=True)
testloader = DataLoader(testset, batch_size=config.BATCH_SIZE)


def train_model(lambda_sparse):
    model = PrunableNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    for epoch in range(config.EPOCHS):
        model.train()
        loop = tqdm(trainloader)

        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)

            ce_loss = F.cross_entropy(outputs, labels)
            sp_loss = sparsity_loss(model)

            loss = ce_loss + lambda_sparse * sp_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(loss=loss.item())

    acc = evaluate(model, testloader, device)
    sparsity = calculate_sparsity(model, config.THRESHOLD)

    return acc, sparsity, model


if __name__ == "__main__":
    results = []

    for lam in config.LAMBDA_VALUES:
        print(f"\nTraining with lambda = {lam}")
        acc, sparsity, model = train_model(lam)

        results.append((lam, acc, sparsity))

    print("\nFinal Results:")
    for r in results:
        print(f"Lambda: {r[0]} | Accuracy: {r[1]:.2f}% | Sparsity: {r[2]:.2f}%")