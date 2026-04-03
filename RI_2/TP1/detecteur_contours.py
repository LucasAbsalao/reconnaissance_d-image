import numpy as np
from skimage.morphology import erosion, dilation, reconstruction
from skimage.morphology import diamond, disk, octagon, star
from skimage.morphology import footprint_rectangle as rectangle
from skimage.morphology import label
from skimage.segmentation import watershed
from skimage import color
from PIL import Image
from scipy import ndimage as ndi
from matplotlib import pyplot as plt

# Definition de différents éléments structurants
# Par defaut, l'origine est au centre
se1 = np.ones((15,15)) # square (boules 8-connexes)
se2 = rectangle((15,15)) # equivalent au précédent
se3 = np.ones((7)) # segment de longueur 7
se4 = diamond(7) # boule 4-connexe de rayon 7 
se5 = disk(25) # boule euclidienne de rayon 25
se6 = np.array([[0, 0, 1, 1, 1], # E.S. plat arbitraire
                [0, 1, 0, 0, 0,],
                [0, 1, 1, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 1, 1, 1]], dtype=np.uint8)
se7 = np.array([[7, 6, 6, 6, 7], # E.S. non plat
                [6, 5, 4, 5, 6],
                [6, 4, 0, 4, 6],
                [6, 5, 4, 5, 6],
                [7, 6, 6, 6, 7]], dtype=np.uint8)
se8 = np.array([[0,1,0], # E.S. non plat
                [1,1,1],
                [0,1,0],], dtype=np.uint8)
se9 = disk(3)

# Ouvrir une image en niveau de gris et conversion en tableau numpy
# au format uint8 (entier non signé entre 0 et 255)
img =  np.asarray(Image.open('./images/clock.png')).astype(np.uint8)

# Ouvrir une image binaire et conversion en tableau numpy
# au format booléen (code sur 0 et 1)
imgBin =  np.asarray(Image.open('./images/ghost.png')).astype(np.bool_)

imgDilG = dilation(img, se8)
imgEroG = erosion(img, se8)

gradientExt = imgDilG - img
gradientInt = img - imgEroG
laplace = gradientExt - gradientInt