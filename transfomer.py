# This file contains helper functions for the perspective transform
# It's separate so we can reuse it in different projects

import numpy as np
import cv2

# This function orders the 4 corner points in a specific order:
# top-left, top-right, bottom-right, bottom-left
def order_points(pts):
    # Create a 4x2 array of zeros
    rect = np.zeros((4, 2), dtype="float32")
    
    # The top-left point will have the smallest sum (x + y)
    # The bottom-right point will have the largest sum (x + y)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # The top-right point will have the smallest difference (x - y)
    # The bottom-left point will have the largest difference (x - y)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect

# This function applies the perspective transform to "unwarp" the image
# It takes the original image and the 4 corner points of the document
def four_point_transform(image, pts):
    # Order the points
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    # Calculate the width of the new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    
    # Calculate the height of the new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    
    # Define the destination points (a perfect rectangle)
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    
    # Calculate the perspective transform matrix
    M = cv2.getPerspectiveTransform(rect, dst)
    
    # Apply the transform to get the top-down view
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped