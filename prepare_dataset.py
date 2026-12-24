#use python's pathlib library to let us access images easily
from pathlib import Path

#import function from scikit-learn to randomly split images into sets whilst preserving consistent ratio of good and bad images (stratifying)
from sklearn.model_selection import train_test_split

#import the ability to use image operations from pillow
from PIL import Image

#imports transforms from torchvision so we can conver image to tensor
from torchvision import transforms

#imports models from torchvision for normalizing data
from torchvision import models

#import ResNet18 weights for normalization via mean and sdev
preprocess = models.ResNet18_Weights.DEFAULT.transforms()

mean = preprocess.mean
sdev = preprocess.std

#initializes list of tuples to hold [path to an image, good/bad part label]
images = []
#initializes list of only seenlabels
labels = []

#pipeline to resize image, convert its data to tensor-legible form, and normalize the data
compose = transforms.Compose([
    #resize image
    transforms.Resize((224, 224)), 

    #convert data to tensor legible data
    transforms.ToTensor(),

    #normalize tensor data
    transforms.Normalize(mean, sdev)
])

#first parameter: a string that is the path to a directory filled with images
#second parameter: an int 0 or 1 to label the images good or bad
def label_img(directory: str, label: int): 
    #converts the string to an actionable path
    route = Path(directory)

    #for every png in the directory, label it with the given label, append to list
    for item in route.glob("*.png"):
        #tuple from img path and label
        labeled_img = (item, label)
        #add tuple to list
        images.append(labeled_img)

#good images
label_img("dataset/metal_nut/train/good", 0)
label_img("dataset/metal_nut/test/good", 0)
#bad images
label_img("dataset/metal_nut/test/bent", 1)
label_img("dataset/metal_nut/test/color", 1)
label_img("dataset/metal_nut/test/flip", 1)
label_img("dataset/metal_nut/test/scratch", 1)

#check each entry in the images array
for entry in images:
    #fill the list of seen labels
    labels.append(entry[1])

#stratifying to split into training and validation/testing
#preserve ratio of good to defective in "labels" list, split images at ratio of 0.7/0.3 into train_images/validation_and_testing
train_images, validation_and_testing_images = train_test_split(
    images,
    test_size=0.3,
    random_state=42,
    stratify=labels

)
#create a smaller labels array, scaled down to the size of our validation/testing sublist
validation_and_testing_labels = []
for i in validation_and_testing_images:
    validation_and_testing_labels.append(i[1])

#stratify again to split half of validation_and_testing_images into validation and half into testing
#made a new "labels" style list now based validation_and_testing_images, size has to match so we cant use "labels"
validation, testing = train_test_split(
    validation_and_testing_images,
    test_size=0.5,
    random_state=42,
    stratify=validation_and_testing_labels

)
#-----------------------------------------------------------------------------------------------------
#testing
#-----------------------------------------------------------------------------------------------------

#verify number of bad to good and bad percentages in a given list
#takes advantage of the fact that bad parts are labeled 1 and good parts are labeled 0
#sum of 1's in a list is number of bad parts, list size - bad_count is good parts
def distribution(arr):
    bad_count = 0
    for i in arr:
        bad_count += i[1]

    print("good_num: " + str(len(arr) - bad_count))
    print("bad_num: " + str(bad_count))
    print("bad %: " + str((bad_count/len(arr))*100))
    print("good % : " + str ((1 - (bad_count/len(arr)))*100))





#print stements for testing

#check distribution    
distribution(train_images)
distribution(validation)
distribution(testing)

#check for common elements in the lists
common = set(train_images).intersection(set(validation_and_testing_images))
common2 = set(validation).intersection(set(testing))

print(common)
print(common2)