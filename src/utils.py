import cv2

def blur_region(img, box, ksize=(51,51)):
    x1,y1,x2,y2 = box
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return img
    blurred = cv2.GaussianBlur(roi, ksize, 0)
    img[y1:y2, x1:x2] = blurred
    return img

def mask_region(img, box, color=(0,0,0)):
    x1,y1,x2,y2 = box
    cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    return img

def pixelate_region(img, box, blocks=10):
    x1,y1,x2,y2 = box
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return img
    h,w = roi.shape[:2]
    x_blocks = max(1, blocks)
    temp = cv2.resize(roi, (x_blocks, x_blocks), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(temp, (w,h), interpolation=cv2.INTER_NEAREST)
    img[y1:y2, x1:x2] = pixelated
    return img
