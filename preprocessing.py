# import torch
# from torchvision.transforms import ToTensor,Lambda , transforms
# import matplotlib.pyplot as plt
#
# from torch.utils.data import DataLoader
#
# train_dataloader = DataLoader(training_data , batch_size=64, shuffle=True)
# test_dataloader = DataLoader(test_data , batch_size=64, shuffle=True)
#
# transform to tensorflow
# transofrm = transforms.Compose([
#     transmorms.Resize(256),
#     CenterCrop
#     totensor
#     normalize(mean=[0.454])
# ])
#
# image  = transform(image).unsquueq(0)
# import matplotlib.pyplot as plt
#
# loaddata
#
# def load_data(data_dir , batchsize= 32 , augumentation false):
#         transform = transforms.compose([
#             transforms.resize((128,128)),
#             transforms.totensor(),
#             transforms.normalize(mean = [0.5,0.5,0.5], std =[0.5,0.5,0.5])
#         ])
#
#         if augumented :
#             transform = transform.compose([
#                 transform.resize((128,128)),
#                 transform.randomHorizantalFlip(),
#                 transform.collerjitter(),
#                 transform.totensor(),
#                 transforms.normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
#
#             ])
#
#
#
#             train_data = datasets.ImageFolder(root = f"{data_dir}/train", transform = transform)
#             val_data = datasets.ImageFolder(root = f"{data_dir}/test", transform = transform)
#
#             train_loader = DataLoader(train_data , batchsize = batchsize , shuffle = True)
#             val_loader = DataLoader(val_data , batchsize = batchsize , shuffle = True)
#
#             return train_loader , val_loader , train_data.classes
#
#
# def visualize_data(train_loader , classes , num_samples = 5):
#     dataitr = iter(train_loader)
#     image , labels = next(dataitr)
#
#     images = images.numpy().transpose(0,2,3,1)
#     # images = (images*0.5) +0.5(to denormalize)
#
#
#     fig , axes = plt.Subplot(1,5,figsize = (15,3))
#     for i in range(5):
#         axes[i].imshow(np.clip(images[i],0,1))
#         axes[i].axes('off')
#
#         plt.show()









import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np

def load_data(data_dir, batchsize=32, augmentation=False):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Standard normalization
    ])

    if augmentation:
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Apply augmentation
        ])

    train_data = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
    val_data = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform)

    train_loader = DataLoader(train_data, batch_size=batchsize, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batchsize, shuffle=True)

    return train_loader, val_loader, train_data.classes

def visualize_data(train_loader, classes, num_samples=5):
    data_itr = iter(train_loader)
    images, labels = next(data_itr)

    images = images.numpy().transpose(0, 2, 3, 1)
    images = (images * 0.5) + 0.5

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for i in range(num_samples):
        axes[i].imshow(np.clip(images[i], 0, 1))
        axes[i].set_title(classes[labels[i]])
        axes[i].axis('off')

    plt.show()






