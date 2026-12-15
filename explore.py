#import the ability to use image operations from pillow
from PIL import Image

#imports transforms from torchvision so we can conver image to tensor
from torchvision import transforms

#imports models from torchvision for normalizing data
from torchvision import models

#fetching the preprocesing config to get mean/sdev stats for normalizing data
preprocess = models.ResNet18_Weights.DEFAULT.transforms()

mean = preprocess.mean
sdev = preprocess.std

#pipeline to resize image, convert its data to tensor-legible form, and normalize the data
compose = transforms.Compose([
    #resize image
    transforms.Resize((224, 224)), 

    #convert data to tensor legible data
    transforms.ToTensor(),

    #normalize tensor data
    transforms.Normalize(mean, sdev)
])

#open the first training image, saved as variable img
#print its dimensions, colour mode then the image itself
with Image.open("E:/quality-inspection/dataset/metal_nut/train/good/000.png") as img:
    print(img.size)
    print(img.mode)
    img.show()

    #passes img through the compose pipeline on line 17, now its called tensor
    tensor = compose(img)

#print tensor's properties
print (tensor.shape)
print (tensor.dtype)
print (tensor.min())
print (tensor.max())


