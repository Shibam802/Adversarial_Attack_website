# # backend/train_detector.py
# import os
# import random
# import argparse
# from tqdm import tqdm
# from PIL import Image
# import numpy as np

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, Dataset
# from torchvision import datasets, transforms, models

# # ----- Local Histogram Equalization -----
# import cv2
# def local_hist_eq_pil(pil_img):
#     arr = np.array(pil_img)
#     yuv = cv2.cvtColor(arr, cv2.COLOR_RGB2YUV)
#     yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
#     out = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
#     return Image.fromarray(out)

# # ----- Simple dataset wrapper (ImageFolder works too) -----
# # We'll use torchvision.datasets.ImageFolder for clean/adversarial structure.

# # ----- Utilities for normalization -----
# IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
# IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

# def normalize_tensor(x):
#     # x in [0,1] range
#     return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)

# def clamp01(x):
#     return torch.clamp(x, 0.0, 1.0)

# # ----- Attacks (on tensors in [0,1]) -----
# def fgsm(image, label, model, eps, device):
#     image = image.clone().detach().to(device)
#     image.requires_grad = True
#     out = model(normalize_tensor(image))
#     loss = nn.CrossEntropyLoss()(out, label.to(device))
#     model.zero_grad()
#     loss.backward()
#     grad = image.grad.data
#     adv = image + eps * grad.sign()
#     return clamp01(adv.detach())

# def pgd(image, label, model, eps, alpha, iters, device):
#     ori = image.clone().detach().to(device)
#     adv = ori.clone().detach().to(device)
#     adv.requires_grad = True
#     for _ in range(iters):
#         out = model(normalize_tensor(adv))
#         loss = nn.CrossEntropyLoss()(out, label.to(device))
#         model.zero_grad()
#         if adv.grad is not None:
#             adv.grad.data.zero_()
#         loss.backward()
#         adv = adv + alpha * adv.grad.sign()
#         # projection
#         adv = torch.max(torch.min(adv, ori + eps), ori - eps)
#         adv = clamp01(adv.detach())
#         adv.requires_grad = True
#     return adv.detach()

# # ----- Main training routine -----
# def main(args):
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     print("Device:", device)

#     # transforms: LHE -> resize -> ToTensor -> normalize
#     train_transform = transforms.Compose([
#         transforms.Lambda(lambda img: local_hist_eq_pil(img)),
#         transforms.Resize((224,224)),
#         transforms.ToTensor()
#     ])
#     val_transform = transforms.Compose([
#         transforms.Lambda(lambda img: local_hist_eq_pil(img)),
#         transforms.Resize((224,224)),
#         transforms.ToTensor()
#     ])

#     # Expect folder structure:
#     # backend/data/train/clean, backend/data/train/adversarial (adversarial optional)
#     train_root = os.path.join(args.data_dir, 'train')
#     val_root   = os.path.join(args.data_dir, 'val')

#     train_dataset = datasets.ImageFolder(train_root, transform=train_transform)
#     val_dataset   = datasets.ImageFolder(val_root, transform=val_transform)

#     train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
#     val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

#     # Build model (pretrained ResNet18, fine-tune last layers)
#     model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
#     # replace fc
#     in_features = model.fc.in_features
#     model.fc = nn.Sequential(
#         nn.Linear(in_features, 256),
#         nn.ReLU(),
#         nn.Dropout(0.3),
#         nn.Linear(256, 2)
#     )
#     model = model.to(device)

#     # freeze earlier layers, unfreeze layer4 + fc
#     for name, param in model.named_parameters():
#         param.requires_grad = False
#     # unfreeze layer4 and fc
#     for param in model.layer4.parameters():
#         param.requires_grad = True
#     for param in model.fc.parameters():
#         param.requires_grad = True

#     optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
#     scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
#     criterion = nn.CrossEntropyLoss()

#     best_val_acc = 0.0
#     best_path = os.path.join(args.save_dir, 'best_detector.pth')
#     os.makedirs(args.save_dir, exist_ok=True)

#     print("Starting training for", args.epochs, "epochs")
#     for epoch in range(args.epochs):
#         model.train()
#         running_loss = 0.0
#         running_correct = 0
#         running_total = 0

#         pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
#         for imgs, labels in pbar:
#             imgs = imgs.to(device)               # [B,3,H,W] in [0,1]
#             labels = labels.to(device)

#             # Decide which images to turn into adversarials (mix)
#             # sample random mask where we convert some fraction to adversarial
#             is_adv = (torch.rand(imgs.size(0)) < args.adv_fraction).to(device)  # True -> make adversarial
#             imgs_adv = imgs.clone().detach()
#             if is_adv.any():
#                 # For those indices, craft adversarial examples using model's current weights (untargeted)
#                 idxs = is_adv.nonzero(as_tuple=False).squeeze(1)
#                 # For attack we need labels for the full model (not detector label). However we craft attacks to change model's prediction.
#                 # We'll attack using the same model (detector) — this is the standard adversarial training pattern for robust detectors.
#                 for i in idxs:
#                     x = imgs[i:i+1]
#                     y_pred = model(normalize_tensor(x)).argmax(dim=1).detach()
#                     if args.attack == 'fgsm':
#                         adv_x = fgsm(x, y_pred, model, args.eps, device)
#                     else:
#                         adv_x = pgd(x, y_pred, model, args.eps, args.alpha, args.pgd_iters, device)
#                     imgs_adv[i] = adv_x

#             inputs = imgs_adv  # mixed batch with some adv, some clean
#             optimizer.zero_grad()
#             outputs = model(normalize_tensor(inputs))
#             # label mapping: our dataset folder names must be: "clean" -> class 0, "adversarial" -> class 1
#             # But since we used ImageFolder across train root, actual labels correspond to folder mapping.
#             # We want to label as "clean"=0 and anything crafted as adversarial should be labeled 1 if originally clean.
#             # To keep it simple: we will trust folder labels (if train data contains adversarial images, they will have label 1).
#             # For on-the-fly attacks from clean images, we also want to label them as adversarial in the loss.
#             # So we create target_labels which are original labels but override for examples that were converted to adv.
#             target_labels = labels.clone()
#             # Map: folder mapping: if class_to_idx has different ordering, adjust: we expect folder names clean/adversarial
#             # For indices we converted to adv, set label to adversarial class:
#             adv_class = None
#             # derive mapping: safe approach -- check class_to_idx from dataset
#             class_to_idx = train_dataset.class_to_idx  # e.g. {'clean': 0, 'adversarial': 1}
#             # find index for 'adversarial' folder name (if exists)
#             adv_class = class_to_idx.get('adversarial', None)
#             clean_class = class_to_idx.get('clean', None)
#             if adv_class is None or clean_class is None:
#                 # If folders are named differently, assume label 0=clean, 1=adv
#                 adv_class = 1
#                 clean_class = 0
#             # For items that were originally clean but converted to adv, set target to adv_class
#             # Items originally labelled clean have label == clean_class
#             to_set = (labels == clean_class) & is_adv.to(device)
#             if to_set.any():
#                 target_labels[to_set] = adv_class

#             loss = criterion(outputs, target_labels)
#             loss.backward()
#             optimizer.step()

#             _, preds = torch.max(outputs, 1)
#             running_loss += loss.item() * imgs.size(0)
#             running_correct += (preds == target_labels).sum().item()
#             running_total += imgs.size(0)

#             pbar.set_postfix(loss=running_loss/running_total, acc=100*running_correct/running_total)

#         scheduler.step()

#         # validation
#         model.eval()
#         val_correct = 0
#         val_total = 0
#         with torch.no_grad():
#             for imgs, labels in val_loader:
#                 imgs = imgs.to(device)
#                 labels = labels.to(device)
#                 outputs = model(normalize_tensor(imgs))
#                 _, preds = torch.max(outputs, 1)
#                 val_correct += (preds == labels).sum().item()
#                 val_total += labels.size(0)
#         val_acc = 100.0 * val_correct / val_total if val_total>0 else 0.0
#         print(f"Epoch {epoch+1} finished. Val Acc: {val_acc:.2f}%")

#         # save best
#         if val_acc > best_val_acc:
#             best_val_acc = val_acc
#             torch.save({
#                 'epoch': epoch+1,
#                 'model_state': model.state_dict(),
#                 'optimizer_state': optimizer.state_dict(),
#                 'val_acc': val_acc
#             }, best_path)
#             print("Saved best model to", best_path)

#     print("Training complete. Best Val Acc:", best_val_acc)

# if __name__ == '__main__':
#     p = argparse.ArgumentParser()
#     p.add_argument('--data-dir', default='data', help='folder with train/ and val/ subfolders')
#     p.add_argument('--save-dir', default='.', help='where to save model')
#     p.add_argument('--epochs', type=int, default=12)
#     p.add_argument('--batch-size', type=int, default=32)
#     p.add_argument('--lr', type=float, default=3e-4)
#     p.add_argument('--adv-fraction', type=float, default=0.5, help='fraction of batch converted to adversarial on-the-fly')
#     p.add_argument('--attack', choices=['fgsm','pgd'], default='pgd')
#     p.add_argument('--eps', type=float, default=0.03)
#     p.add_argument('--alpha', type=float, default=0.007)
#     p.add_argument('--pgd-iters', type=int, default=10)
#     args = p.parse_args()
#     main(args)





# import os
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms, models
# from tqdm import tqdm
# import numpy as np

# # -----------------------------
# # High-pass filter (batch-safe)
# # -----------------------------
# def high_pass_tensor(img_tensor):
#     """
#     img_tensor: [B,C,H,W] or [C,H,W]
#     returns high-pass filtered tensor with same shape
#     """
#     if img_tensor.dim() == 3:  # [C,H,W] → add batch
#         img_tensor = img_tensor.unsqueeze(0)
#     B, C, H, W = img_tensor.shape

#     kernel = torch.tensor([[[0,-1,0],[-1,4,-1],[0,-1,0]]], dtype=torch.float32)
#     kernel = kernel.unsqueeze(0).to(img_tensor.device)  # [1,1,3,3]
#     kernel = kernel.repeat(C,1,1,1)  # [C,1,3,3]

#     hp = F.conv2d(img_tensor, kernel, padding=1, groups=C)
#     hp = torch.abs(hp)
#     hp = torch.clamp(hp, 0.0, 4.0)/4.0
#     return hp

# # -----------------------------
# # PGD attack
# # -----------------------------
# def pgd_attack(model, images, labels, epsilon=0.03, alpha=0.005, iters=10):
#     images = images.clone().detach().to(images.device)
#     ori_images = images.clone()
#     for _ in range(iters):
#         images.requires_grad = True
#         outputs = model(images)
#         loss = F.cross_entropy(outputs, labels)
#         model.zero_grad()
#         loss.backward()
#         images = images + alpha * images.grad.sign()
#         images = torch.max(torch.min(images, ori_images+epsilon), ori_images-epsilon)
#         images = torch.clamp(images,0,1).detach()
#     return images

# # -----------------------------
# # CNN Detector (6-channel input)
# # -----------------------------
# class DetectorCNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv2d(6,16,3,padding=1), nn.ReLU(), nn.BatchNorm2d(16),
#             nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.BatchNorm2d(32),
#             nn.AdaptiveAvgPool2d(4),
#             nn.Flatten(),
#             nn.Linear(32*4*4,64),
#             nn.ReLU(),
#             nn.Linear(64,2)
#         )
#     def forward(self, x):
#         return self.net(x)

# # -----------------------------
# # Data loaders (CIFAR-100)
# # -----------------------------
# def build_dataloaders(batch_size=64, subset_size=500):
#     transform = transforms.Compose([transforms.ToTensor()])
#     train_ds = datasets.CIFAR100(root="./data", train=True, download=True, transform=transform)
#     test_ds = datasets.CIFAR100(root="./data", train=False, download=True, transform=transform)
#     if subset_size:
#         train_ds = Subset(train_ds, list(range(subset_size)))
#         test_ds = Subset(test_ds, list(range(256)))
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
#     test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
#     return train_loader, test_loader

# # -----------------------------
# # Train detector
# # -----------------------------
# def train_detector():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     train_loader, _ = build_dataloaders()
    
#     # Pretrained model for generating adversarial images
#     model = models.resnet18(pretrained=True)
#     model.fc = nn.Linear(model.fc.in_features, 100)
#     model = model.to(device)
#     model.eval()
    
#     detector = DetectorCNN().to(device)
#     optimizer = torch.optim.Adam(detector.parameters(), lr=1e-3)
#     criterion = nn.CrossEntropyLoss()
    
#     for epoch in range(10):
#         detector.train()
#         total_loss, total_acc = 0, 0
#         for imgs, _ in tqdm(train_loader):
#             imgs = imgs.to(device)
#             labels = torch.randint(0,100,(imgs.size(0),), device=device)  # dummy labels for PGD
            
#             # Generate adversarial images
#             adv_imgs = pgd_attack(model, imgs, labels, epsilon=0.03, alpha=0.005, iters=10)
            
#             # High-pass features
#             clean_hp = high_pass_tensor(imgs)          # [B,3,H,W]
#             adv_hp   = high_pass_tensor(adv_imgs)      # [B,3,H,W]
#             diff_hp  = torch.abs(adv_hp - clean_hp)    # [B,3,H,W]
            
#             # Concatenate along channel dimension → 6 channels
#             X = torch.cat([clean_hp, diff_hp], dim=1)  # [B,6,H,W]
#             y = torch.ones(len(imgs), dtype=torch.long, device=device)  # label=1 for adversarial
            
#             # Forward + backward
#             optimizer.zero_grad()
#             logits = detector(X)
#             loss = criterion(logits, y)
#             loss.backward()
#             optimizer.step()
            
#             preds = torch.argmax(logits, dim=1)
#             acc = (preds == y).float().mean()
#             total_loss += loss.item()
#             total_acc += acc.item()
#         print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={total_acc/len(train_loader):.4f}")
    
#     os.makedirs("./outputs", exist_ok=True)
#     torch.save(detector.state_dict(), "./outputs/detector_cnn.pth")
#     print("CNN Detector saved at ./outputs/detector_cnn.pth")

# # -----------------------------
# # Run training
# # -----------------------------
# if __name__ == "__main__":
#     torch.manual_seed(42)
#     np.random.seed(42)
#     train_detector()




# import os
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms, models
# from tqdm import tqdm
# import numpy as np

# # -----------------------------
# # High-pass filter (batch-safe)
# # -----------------------------
# def high_pass_tensor(img_tensor):
#     if img_tensor.dim() == 3:
#         img_tensor = img_tensor.unsqueeze(0)
#     B, C, H, W = img_tensor.shape
#     kernel = torch.tensor([[[0,-1,0],[-1,4,-1],[0,-1,0]]], dtype=torch.float32)
#     kernel = kernel.unsqueeze(0).to(img_tensor.device)
#     kernel = kernel.repeat(C,1,1,1)
#     hp = F.conv2d(img_tensor, kernel, padding=1, groups=C)
#     hp = torch.abs(hp)
#     hp = torch.clamp(hp,0,4)/4
#     return hp

# # -----------------------------
# # PGD attack (training)
# # -----------------------------
# def pgd_attack(model, images, labels, epsilon=0.03, alpha=0.005, iters=10):
#     images = images.clone().detach().to(images.device)
#     ori_images = images.clone().detach()
#     for _ in range(iters):
#         images.requires_grad = True
#         outputs = model(images)
#         loss = F.cross_entropy(outputs, labels)
#         model.zero_grad()
#         loss.backward()
#         images = images + alpha * images.grad.sign()
#         images = torch.max(torch.min(images, ori_images+epsilon), ori_images-epsilon)
#         images = torch.clamp(images,0,1).detach()
#     return images

# # -----------------------------
# # PGD attack (testing, no autograd issues)
# # -----------------------------
# def pgd_attack_eval(model, images, labels, epsilon=0.03, alpha=0.005, iters=10):
#     images = images.clone().detach().to(images.device)
#     ori_images = images.clone().detach()
#     model.eval()
#     for _ in range(iters):
#         with torch.enable_grad():
#             images.requires_grad = True
#             outputs = model(images)
#             loss = F.cross_entropy(outputs, labels)
#             model.zero_grad()
#             loss.backward()
#             images = images + alpha * images.grad.sign()
#             images = torch.max(torch.min(images, ori_images+epsilon), ori_images-epsilon)
#             images = torch.clamp(images,0,1).detach()
#     return images

# # -----------------------------
# # Detector CNN
# # -----------------------------
# class DetectorCNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv2d(6,16,3,padding=1), nn.ReLU(), nn.BatchNorm2d(16),
#             nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.BatchNorm2d(32),
#             nn.AdaptiveAvgPool2d(4),
#             nn.Flatten(),
#             nn.Linear(32*4*4,64),
#             nn.ReLU(),
#             nn.Linear(64,2)
#         )
#     def forward(self, x):
#         return self.net(x)

# # -----------------------------
# # Data loaders
# # -----------------------------
# def build_dataloaders(batch_size=64, subset_size=500):
#     transform = transforms.Compose([transforms.ToTensor()])
#     train_ds = datasets.CIFAR100(root="./data", train=True, download=True, transform=transform)
#     test_ds = datasets.CIFAR100(root="./data", train=False, download=True, transform=transform)
#     if subset_size:
#         train_ds = Subset(train_ds, list(range(subset_size)))
#         test_ds = Subset(test_ds, list(range(256)))
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
#     test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
#     return train_loader, test_loader

# # -----------------------------
# # Train detector
# # -----------------------------
# def train_detector():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     train_loader, test_loader = build_dataloaders()
    
#     adv_model = models.resnet18(pretrained=True)
#     adv_model.fc = nn.Linear(adv_model.fc.in_features, 100)
#     adv_model = adv_model.to(device)
#     adv_model.eval()
    
#     detector = DetectorCNN().to(device)
#     optimizer = torch.optim.Adam(detector.parameters(), lr=1e-3)
#     criterion = nn.CrossEntropyLoss()

#     for epoch in range(10):
#         detector.train()
#         total_loss, total_acc = 0, 0
#         for imgs, _ in tqdm(train_loader):
#             imgs = imgs.to(device)
#             labels_adv = torch.randint(0,100,(imgs.size(0),), device=device)

#             adv_imgs = pgd_attack(adv_model, imgs, labels_adv)

#             clean_hp = high_pass_tensor(imgs)
#             adv_hp = high_pass_tensor(adv_imgs)
#             diff_hp = torch.abs(adv_hp - clean_hp)

#             # Detector input: batch of clean + adversarial images
#             X = torch.cat([clean_hp, adv_hp], dim=0)             # [2B,3,H,W]
#             diff = torch.cat([torch.zeros_like(clean_hp), diff_hp], dim=0)  # [2B,3,H,W]
#             X = torch.cat([X, diff], dim=1)                      # [2B,6,H,W]

#             y = torch.cat([torch.zeros(len(imgs)), torch.ones(len(imgs))], dim=0).long().to(device)

#             optimizer.zero_grad()
#             logits = detector(X)
#             loss = criterion(logits, y)
#             loss.backward()
#             optimizer.step()

#             preds = torch.argmax(logits, dim=1)
#             acc = (preds == y).float().mean()
#             total_loss += loss.item()
#             total_acc += acc.item()
        
#         print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={total_acc/len(train_loader):.4f}")
#         test_detector(detector, adv_model, device, test_loader)
    
#     os.makedirs("./outputs", exist_ok=True)
#     torch.save(detector.state_dict(), "./outputs/detector_cnn.pth")
#     print("CNN Detector saved at ./outputs/detector_cnn.pth")

# # -----------------------------
# # Test detector (clean vs adversarial)
# # -----------------------------
# def test_detector(detector, adv_model, device, test_loader):
#     detector.eval()
#     correct, total = 0, 0
#     for imgs, _ in test_loader:
#         imgs = imgs.to(device)
#         labels_adv = torch.randint(0,100,(imgs.size(0),), device=device)
#         adv_imgs = pgd_attack_eval(adv_model, imgs, labels_adv)

#         clean_hp = high_pass_tensor(imgs)
#         adv_hp = high_pass_tensor(adv_imgs)
#         diff_hp = torch.abs(adv_hp - clean_hp)

#         # Test batch: clean + adversarial
#         X = torch.cat([clean_hp, adv_hp], dim=0)
#         diff = torch.cat([torch.zeros_like(clean_hp), diff_hp], dim=0)
#         X = torch.cat([X, diff], dim=1)

#         y_true = torch.cat([torch.zeros(len(imgs)), torch.ones(len(imgs))], dim=0).long().to(device)

#         logits = detector(X)
#         preds = torch.argmax(logits, dim=1)
#         correct += (preds == y_true).sum().item()
#         total += len(y_true)
#     print(f"Test accuracy: {correct/total:.4f}")

# # -----------------------------
# # Run training
# # -----------------------------
# if __name__ == "__main__":
#     torch.manual_seed(42)
#     np.random.seed(42)
#     train_detector()



"""
Case Study: Adversarial Example Detection with LHE + Butterworth HPF

This script trains a binary detector that distinguishes clean vs adversarial
images by applying Local Histogram Equalization (LHE) and a Butterworth
High-Pass Filter (HPF) to images, then training a ResNet50 classifier.

Requirements:
  pip install torch torchvision torchaudio
  pip install numpy scipy opencv-python matplotlib
  # For some advanced attacks you can install torchattacks:
  pip install torchattacks

Usage:
  - Edit CONFIG section to choose dataset (MNIST or CIFAR10), device, and
    training hyperparameters.
  - Run: python case_study_detector.py

Notes:
  - This script implements FGSM and PGD attacks; for DeepFool/C&W/UAP
    use external libraries (torchattacks or advertorch) and the provided
    wrapper functions.

"""

import os
import random
from typing import Tuple
import numpy as np
from math import ceil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms, models

import cv2
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import matplotlib.pyplot as plt

# ----------------------- CONFIG -----------------------
DATASET = 'CIFAR10'  # 'MNIST' or 'CIFAR10'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 64
NUM_WORKERS = 4
EPOCHS = 10
LR = 1e-4
LHE_WINDOW = 31  # odd integer
BUTTER_D0 = 30   # cutoff radius in frequency domain (tweak per dataset)
BUTTER_ORDER = 2
ADV_EPS = 8/255.0  # for FGSM/PGD (use appropriate scaling for dataset)
PGD_ITERS = 40
SAVEDIR = './outputs'
os.makedirs(SAVEDIR, exist_ok=True)
# ------------------------------------------------------

# Utilities ------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

# ----------------- Local Histogram Equalization (LHE) ---------------
# We'll use OpenCV CLAHE applied per-channel with a sliding-window like effect
# implemented by resizing patches and merging. For speed we use CLAHE with a
# tileGridSize derived from window size.

def apply_lhe_image(img: np.ndarray, window: int = 31) -> np.ndarray:
    """Apply Local Histogram Equalization (CLAHE) to a color image.

    img: HxWxC, values in [0,255] uint8
    window: odd integer; maps to tileGridSize for CLAHE
    returns processed image float32 in range [0,1]
    """
    if img.dtype != np.uint8:
        img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = img

    # tileGridSize - number of contextual regions in row/col
    # approximate tileGridSize so that tile size ~ window
    h, w = img_u8.shape[:2]
    tiles_x = max(1, w // window)
    tiles_y = max(1, h // window)
    tileGridSize = (max(1, tiles_x), max(1, tiles_y))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=tileGridSize)
    out = np.zeros_like(img_u8)
    # apply per-channel
    if img_u8.ndim == 2 or img_u8.shape[2] == 1:
        out = clahe.apply(img_u8)
    else:
        for c in range(img_u8.shape[2]):
            out[:, :, c] = clahe.apply(img_u8[:, :, c])

    out = out.astype(np.float32) / 255.0
    return out

# ---------------- Butterworth High-Pass Filter -------------------

def butterworth_highpass_image(img: np.ndarray, d0: float = 30.0, n: int = 2) -> np.ndarray:
    """Apply a Butterworth high-pass filter in the frequency domain.

    img: HxWxC or HxW float32 in [0,1]
    returns filtered image (real part) normalized to [0,1]
    """
    # Work per-channel
    if img.ndim == 2:
        channels = 1
        img_c = img[:, :]
        img_c = img_c[None, :, :]
    else:
        channels = img.shape[2]
        img_c = np.transpose(img, (2, 0, 1))  # C, H, W

    C, H, W = img_c.shape
    # prepare frequency grid
    u = np.arange(0, H) - H // 2
    v = np.arange(0, W) - W // 2
    U, V = np.meshgrid(v, u)  # note ordering for indexing
    D = np.sqrt(U**2 + V**2)

    # Butterworth high-pass transfer function
    Hmask = 1.0 / (1.0 + (d0 / (D + 1e-8))**(2 * n))
    # center value handling: D=0 -> mask ~ 0
    Hmask = fftshift(Hmask)

    out = np.zeros_like(img_c, dtype=np.float32)
    for i in range(C):
        channel = img_c[i]
        # pad to even sizes might help; for simplicity use as-is
        F = fft2(channel)
        F = fftshift(F)
        G = F * Hmask
        G = ifftshift(G)
        g = ifft2(G)
        g_real = np.real(g)
        out[i] = g_real

    if channels == 1:
        result = out[0]
    else:
        result = np.transpose(out, (1, 2, 0))

    # Normalize result to [0,1] for network input
    # use percentile scaling to be robust
    p1, p99 = np.percentile(result, (1, 99))
    result = (result - p1) / (p99 - p1 + 1e-8)
    result = np.clip(result, 0.0, 1.0)
    return result.astype(np.float32)

# ----------------- Adversarial attacks (FGSM & PGD) -----------------

def fgsm_attack(model, images, labels, eps):
    images = images.clone().detach().to(DEVICE)
    labels = labels.to(DEVICE)
    images.requires_grad = True
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()
    grad = images.grad.data
    adv_images = images + eps * grad.sign()
    adv_images = torch.clamp(adv_images, 0, 1)
    return adv_images.detach()


def pgd_attack(model, images, labels, eps, alpha=2/255.0, iters=40):
    images = images.clone().detach().to(DEVICE)
    labels = labels.to(DEVICE)
    ori_images = images.clone().detach()
    adv_images = images.clone().detach()
    for i in range(iters):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        grad = adv_images.grad.data
        adv_images = adv_images + alpha * grad.sign()
        eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        adv_images = torch.clamp(ori_images + eta, min=0, max=1).detach()
    return adv_images

# ---------------- Dataset wrappers ----------------

class PreprocessTransform:
    """Apply LHE and Butterworth HPF, then convert to tensor.
    Input: PIL image or tensor in [0,1]. Output: tensor CxHxW.
    """
    def __init__(self, lhe_window=31, d0=30, order=2, to_gray=False):
        self.lhe_window = lhe_window
        self.d0 = d0
        self.order = order
        self.to_gray = to_gray

    def __call__(self, x):
        # x: PIL Image or Tensor (C,H,W) in [0,1]
        if hasattr(x, 'permute'):
            arr = x.mul(255).permute(1, 2, 0).byte().cpu().numpy()
        else:
            arr = np.array(x)
            if arr.dtype != np.uint8:
                arr = (arr * 255).astype(np.uint8)

        arr = arr.astype(np.uint8)
        lhe = apply_lhe_image(arr, window=self.lhe_window)
        hp = butterworth_highpass_image(lhe, d0=self.d0, n=self.order)
        # optionally grayscale
        if self.to_gray:
            if hp.ndim == 3:
                hp = cv2.cvtColor((hp * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
                hp = hp[:, :, None]
        # to tensor
        hp_t = torch.from_numpy(hp.transpose(2, 0, 1)).float()
        return hp_t

# ---------------- Build datasets and loaders ----------------

def get_dataloaders(dataset_name='CIFAR10'):
    if dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
        in_channels = 1
    elif dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        train = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        test = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        in_channels = 3
    else:
        raise ValueError('Unsupported dataset')

    # Create small subsets for quick experiments (optional)
    # Here we use full trainset; for faster runs you can sample a subset
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    return train_loader, test_loader, in_channels

# --------------- Detector model (ResNet50 binary) ------------------

def get_detector_model(in_channels=3):
    model = models.resnet50(pretrained=True)
    # adapt first conv if channels differ
    if in_channels != 3:
        w = model.conv1.weight.data
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if in_channels == 1:
            model.conv1.weight.data = w.mean(dim=1, keepdim=True)
    # replace final layer for binary classification
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

# ---------------- Training and evaluation ----------------

def train_detector(detector, train_loader, victim_model, preprocess, epochs=5):
    detector = detector.to(DEVICE)
    optimizer = optim.Adam(detector.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    detector.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            # create adversarial batch using victim_model
            # alternate clean and adversarial to balance
            # generate adv with FGSM for speed
            victim_model.eval()
            adv_images = fgsm_attack(victim_model, images, labels, eps=ADV_EPS)

            # prepare detector inputs: apply preprocess to both clean and adv
            batch_inputs = []
            batch_targets = []
            for img, adv, lbl in zip(images, adv_images, labels):
                img_proc = preprocess(img.cpu())
                adv_proc = preprocess(adv.cpu())
                batch_inputs.append(img_proc)
                batch_targets.append(torch.tensor(0))  # 0 clean
                batch_inputs.append(adv_proc)
                batch_targets.append(torch.tensor(1))  # 1 adversarial

            batch_inputs = torch.stack(batch_inputs).to(DEVICE)
            batch_targets = torch.stack(batch_targets).to(DEVICE)

            preds = detector(batch_inputs)
            loss = criterion(preds, batch_targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Step [{i+1}/{len(train_loader)}] Loss: {running_loss/50:.4f}")
                running_loss = 0.0

        # save checkpoint
        torch.save(detector.state_dict(), os.path.join(SAVEDIR, f'detector_epoch_{epoch+1}.pth'))

    print('Training finished')


def evaluate_detector(detector, test_loader, victim_model, preprocess, attack='fgsm'):
    detector = detector.to(DEVICE)
    detector.eval()
    correct = 0
    total = 0

    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # generate adversarial examples according to attack
        if attack == 'fgsm':
            adv_images = fgsm_attack(victim_model, images, labels, eps=ADV_EPS)
        elif attack == 'pgd':
            adv_images = pgd_attack(victim_model, images, labels, eps=ADV_EPS, alpha=2/255.0, iters=PGD_ITERS)
        else:
            # fallback to fgsm
            adv_images = fgsm_attack(victim_model, images, labels, eps=ADV_EPS)

        # create inputs: clean and adv mixed
        inputs = []
        targets = []
        for img, adv in zip(images, adv_images):
            inputs.append(preprocess(img.cpu()))
            targets.append(0)
            inputs.append(preprocess(adv.cpu()))
            targets.append(1)

        inputs = torch.stack(inputs).to(DEVICE)
        targets = torch.tensor(targets).to(DEVICE)

        outputs = detector(inputs)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += targets.numel()

    acc = 100.0 * correct / total
    print(f"Detection accuracy against {attack}: {acc:.2f}%")
    return acc

# ----------------- Main flow -----------------

def main():
    train_loader, test_loader, in_channels = get_dataloaders(DATASET)

    # victim (target) model to generate adversarial examples
    victim = models.resnet50(pretrained=True)
    # adapt final layer to dataset classes
    if DATASET == 'MNIST':
        victim.fc = nn.Linear(victim.fc.in_features, 10)
        victim.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    elif DATASET == 'CIFAR10':
        victim.fc = nn.Linear(victim.fc.in_features, 10)
    victim = victim.to(DEVICE)
    victim.eval()

    # Detector model
    detector = get_detector_model(in_channels=in_channels)

    # Preprocess (LHE + Butterworth)
    preprocess = PreprocessTransform(lhe_window=LHE_WINDOW, d0=BUTTER_D0, order=BUTTER_ORDER, to_gray=False)

    # Train detector (this will generate adversarials from the victim model on the fly)
    print('Start training detector...')
    train_detector(detector, train_loader, victim, preprocess, epochs=EPOCHS)

    # Evaluate on FGSM and PGD
    print('Evaluating detector...')
    evaluate_detector(detector, test_loader, victim, preprocess, attack='fgsm')
    evaluate_detector(detector, test_loader, victim, preprocess, attack='pgd')

    print('All done. Models and outputs saved in', SAVEDIR)

if __name__ == '__main__':
    main()
