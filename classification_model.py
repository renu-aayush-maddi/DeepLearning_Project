import torch.nn as nn
import torch.nn.functional as F
import torch

class DeepANN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(DeepANN, self).__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x



# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class SimpleCNN(nn.Module):
#     def __init__(self):
#         super(SimpleCNN, self).__init__()
#         self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)  # Grayscale image input (1 channel)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)  # Output: 64 x 64 x 64
#         self.fc1 = nn.Linear(64 * 64 * 64, 128)  # Adjusted size based on the output of conv2
#         self.fc2 = nn.Linear(128, 6)  # 6 output classes (no activation, raw logits)

#     def forward(self, x):
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = torch.flatten(x, 1)  # Flatten the tensor (batch_size, -1)
#         x = F.relu(self.fc1(x))
#         x = self.fc2(x)  # Raw logits, no softmax here
#         return x



