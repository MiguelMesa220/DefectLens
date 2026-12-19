#use python's pathlib library to let us access images easily
from pathlib import Path

#initializes array of tuples to hold [path to an image, good/bad part label]
images = []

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



good = 0
bad = 0
#check each tuple in the images array
for tuple in images:
    #if the label on the ith tuple is good
    if(tuple[1] == 0):
         #add to good count
         good += 1
    #if bad
    else:
        #add to bad count
        bad += 1

print(len(images))
print(good)
print(bad)


    


