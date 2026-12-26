import torch
from torch import nn

#this class inherits nn.Module's constructor
class InspectionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        #requirements for first convolutional layer of neural network
        #3 input channels, 16 output channels, 3x3 kernel size, 1 stride, 1 padding
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)