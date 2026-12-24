from torch.utils.data import Dataset
from PIL import Image

#class for getting dataset, getting size and converting an image in the set to tensor 
class InspectionDataset(Dataset):
    #initialize class object, take in image set, take in the image to tensor conversion pipeline
    def __init__(self, image_list, compose):
        self.image_list = image_list
        self.compose = compose
    
    #get size of the list of images
    def __len__(self):
        return len(self.image_list)

    #unpack tuple from list, open the image in the image path portion of the tuple
    #convert image to RGB, pass through the tensor composing pipeline
    def __getitem__(self, requested_image):
        #unpack tuple into path and label variables
        path, label = self.image_list[requested_image]
        
        with Image.open(path) as img:
            #ensures image has 3 colour channels, ResNet18 expects that
            img = img.convert("RGB")
            #converts to tensor form, uses pipeline from compose
            tensor = self.compose(img)

        return (tensor, label)