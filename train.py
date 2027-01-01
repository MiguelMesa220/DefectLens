from torch.utils.data import DataLoader
from dataset import InspectionDataset
from prepare_dataset import train_images, validation, testing, compose
from model import InspectionCNN
from torch import nn


#initialize datasets for on-demand img preprocessing
training_set = InspectionDataset(train_images, compose)
validation_set = InspectionDataset(validation, compose)
testing_set = InspectionDataset(testing, compose)

training_loader = DataLoader(
    dataset = training_set,
    batch_size=32,
    #randomize training to prevent order from influencing the model
    #shuffle to reduce influence of sample order on training
    shuffle=True
)

validation_loader = DataLoader(
    dataset = validation_set,
    batch_size=32,
    shuffle=False
)

testing_loader = DataLoader(
    dataset = testing_set,
    batch_size=32,
    shuffle=False
)

#initialize neural network
model = InspectionCNN()

#loss function formula
criterion = nn.CrossEntropyLoss()

#.shape gives us the dimensions of a tensor
#training loader pulled a batch of 32 images 
for images, labels in training_loader:

    #invoke forward() when we call model(images). we feed the images parameter into the neural network
    outputs = model(images)

    #take the logits and the original image's label and check for correctness to get loss
    loss = criterion(outputs,labels)
    print("Loss: ", loss.item())
    break

    #the input is of dimension 32x3x224x224
    print("Input shape:", images.shape)

    #dimensions of logits after forward pass, 32x2
    print("Output shape:", outputs.shape)

    #32 labels, one dimensional tensor of 32 labels
    print("Labels shape:", labels.shape)

    #logits give the classification scores for each image, the higher logit gives predicted class
    print("Logits:", outputs)
    break

#this gives the total parameters
total_params = 0
for p in model.parameters():
    #numel gives the number of individual values in each tensor
    total_params += p.numel()
print(total_params)

    
    
    




