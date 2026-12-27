import torch
from torch import nn

#this class inherits nn.Module's constructor
class InspectionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        #requirements for first convolutional layer of neural network
        #3 input channels, 16 output channels, 3x3 kernel size, 1 stride, 1 padding
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)


        #replace negative values with zero
        self.relu = nn.ReLU()
        #retain strongest local responses
        self.pool = nn.MaxPool2d(kernel_size=2,stride=2)


        #requirements for second convolutional layer of neural network
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)

        #requirements for third convolutional layer of neural network
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)

        #reduce feature map to 1x1 value
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=1)

        #flatten tensor into matrix of (32 images x 64 features)
        self.flatten = nn.Flatten()

        #fully connected classification layer
        #take in 64 features, output 2 classifications (good or bad)
        self.fc = nn.Linear(in_features=64, out_features=2)

    #x is the input tensor, contains a batch of images
    def forward(self, x):
        #pass x through first convolutional layer
        #dimensions will change from 32x3x224x224 (32 images of RGB values(3) for image of size 224x224)
        #to 32x16x112x112 after pooling (batch of 32 images of 16 filtered images of size 112x112) 
        x = self.conv1(x)

        x = self.relu(x)

        x = self.pool(x)

        #second convolutional layer yields 32x32x56x56 after pooling
        x = self.conv2(x)

        x = self.relu(x)

        x = self.pool(x)

        #third convolutional layer yields 32x64x28x28 after pooling
        x = self.conv3(x)

        x = self.relu(x)

        x = self.pool(x)

        #average pooling, reduce to 32x64x1x1
        x = self.avgpool(x)

        #flatten into 32x64 matrix
        x = self.flatten(x)

        #turn into 32 images with 2 logits each, good or bad
        x = self.fc(x)

        return x

         
