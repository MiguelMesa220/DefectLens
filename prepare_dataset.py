#use python's pathlib library to let us access images easily
from pathlib import Path

#initialize array of tuple to hold image path and whether it's good
images = []

#easily retireve path to good training images
folder = Path("E:/quality-inspection/dataset/metal_nut/train/good")

#get all png's within good training dataset
#glob finds all paths to images ending in png within the specified directory
for item in folder.glob("*.png"):
    #tuple from img path and 0 to represent good
    good_img = (item, 0)
    #add tuple to list
    images.append(good_img)
#prints first 5 img paths, exclusive end
print(images[0:5])
#print number of img paths
print(len(images))
