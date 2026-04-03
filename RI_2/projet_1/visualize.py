import cv2

tree = cv2.imread("tree_image_blur.jpg")

cv2.imshow("tree", tree)
cv2.waitKey(0)
cv2.destroyWindow("tree")