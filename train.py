from torch.utils.data import DataLoader
from dataset import InspectionDataset
from prepare_dataset import train_images, validation, testing, compose
from model import InspectionCNN

#initialize datasets for on-demand img preprocessing
training_set = InspectionDataset(train_images, compose)
validation_set = InspectionDataset(validation, compose)
testing_set = InspectionDataset(testing, compose)

training_loader = DataLoader(
    dataset = training_set,
    batch_size=32,
    #randomize training to prevent order from influencing the model
    #we update the model's weights so we must shuffle.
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

#process images, produce classification scores
model = InspectionCNN()

#.shape gives us how many dimensions something has
for images, labels in training_loader:
    #invoke forward() because we pass an argument
    outputs = model(images)
    break

    #give dimensions of forward pass
    print(outputs.shape)
    
    
    




