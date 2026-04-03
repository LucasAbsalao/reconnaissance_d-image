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

imDil = dilation(img,se1) # Dilatation morphologique
imEro = erosion(img,se1) # Erosion morphologique
imEro2 = erosion(img,se6)

# Affichage avec matplotlib
plt.subplot(141)
plt.imshow(img,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Originale')
plt.subplot(142)
plt.imshow(imDil,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Dilatation (Carré)')
plt.subplot(143)
plt.imshow(imEro,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Erosion (Carré)')
plt.subplot(144)
plt.imshow(imEro2,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Erosion (forme arbitraire)')
plt.show()
# Fermer la fenetre pour passer aux traitements suivants 

#Les gradients
imEroG = erosion(img,se8)
imDilG = dilation(img,se8)
imGradInterieur = img - imEroG
imGradExterieur = imDilG - img
imGradMorphologique = imDilG - imEroG
imLaplacianMorphologique = imGradExterieur - imGradInterieur

plt.figure(figsize=(15, 40))
plt.subplot(151)
plt.imshow(img,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Originale')
plt.subplot(152)
plt.imshow(imGradInterieur,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Gradient Interieur')
plt.subplot(153)
plt.imshow(imGradExterieur,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Gradient Exterieur')
plt.subplot(154)
plt.imshow(imGradMorphologique,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Gradient Morphologique (symétrisée)')
plt.subplot(155)
plt.imshow(imLaplacianMorphologique,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Laplacien Morphologique')
plt.show()



# Fermeture, Ouverture et TopHat
ouverture = dilation(erosion(img, se9), se9.T) 
fermeture = erosion(dilation(img, se9), se9.T)
tophat = img - ouverture
tophat_conjugue = fermeture - img

plt.figure(figsize=(15, 40))
plt.subplot(151)
plt.imshow(img,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Originale')
plt.subplot(152)
plt.imshow(ouverture,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Ouverture')
plt.subplot(153)
plt.imshow(fermeture,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Fermeture')
plt.subplot(154)
plt.imshow(tophat,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Top-Hat')
plt.subplot(155)
plt.imshow(tophat_conjugue,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Top-Hat Conjugue')
plt.show()

imEro3 = erosion(img,se5)
imReco8 = reconstruction(seed=imEro3,mask=img) #Par defaut : 8-connexité
imReco4 = reconstruction(seed=imEro3,mask=img,footprint=diamond(1)) #En 4-connexité
# Affichage avec matplotlib
plt.subplot(141)
plt.imshow(img,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Originale (Référence)')
plt.subplot(142)
plt.imshow(imEro3,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Marqueur (Erosion)')
plt.subplot(143)
plt.imshow(imReco8,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Reconstruction (8-cx)')
plt.subplot(144)
plt.imshow(imReco4,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Reconstruction (4-cx)')
plt.show()

distance_map4 = np.asarray(ndi.distance_transform_cdt(imgBin,metric='taxicab')).astype(np.int16)
distance_map8 = np.asarray(ndi.distance_transform_cdt(imgBin,metric='chessboard')).astype(np.int16)
# Affichage avec matplotlib
plt.subplot(131)
plt.imshow(imgBin,cmap = 'gray',vmin = 0.0,vmax = 1.0)
plt.title('Originale')
plt.subplot(132)
plt.imshow(distance_map4,cmap = 'coolwarm')
plt.title('Transformée en distance d4')
plt.subplot(133)
plt.imshow(distance_map8,cmap = 'coolwarm')
plt.title('Transformée en distance d8')
plt.show()

# Ouvrir une image en niveau de gris et conversion en tableau numpy
# au format uint8 (entier non signé entre 0 et 255)
img_ui =  np.asarray(Image.open('./images/uranium.png')).astype(np.uint8)
# Calcul des minima regionaux (en 8-connexite), par formule duale
img_rec = reconstruction(seed=255 - img_ui,mask=255 - img_ui + 1,footprint=diamond(1))
ui_min_reg = (img_rec != 255 - img_ui + 1)
seeds = label(ui_min_reg,connectivity=2) # Etiquetage des minima (8-connexité)
ui_ws = watershed(img_ui,seeds) # LPE par defaut : Marqueur = Minima Regionaux
ws_display=color.label2rgb(ui_ws,img_ui)
# Affichage avec matplotlib
plt.subplot(131)
plt.imshow(img_ui,cmap = 'gray',vmin = 0.0,vmax = 255.0)
plt.title('Originale')
plt.subplot(132)
plt.imshow(ui_min_reg,cmap = 'gray',vmin = 0.0,vmax = 1.0)
plt.title('Minima régionaux (8-cx)')
plt.subplot(133)
plt.imshow(ws_display)
plt.title('Ligne de Partage des Eaux (brute)')
plt.show()

