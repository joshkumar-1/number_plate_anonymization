import argparse, cv2, numpy as np, time
from ultralytics import YOLO
from ocr_utils import ocr_easyocr, ocr_tesseract
from utils import blur_region, mask_region, pixelate_region

def to_int_box(xyxy):
    x1,y1,x2,y2 = map(int, xyxy)
    x1 = max(0, x1); y1 = max(0, y1)
    return x1,y1,x2,y2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='runs/detect/train/weights/best.pt')
    parser.add_argument('--source', type=str, default='0')
    parser.add_argument('--mode', type=str, default='blur', choices=['blur','mask','pixelate'])
    parser.add_argument('--ocr', action='store_true')
    args = parser.parse_args()

    model = YOLO(args.weights)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)[0]
        annotated = frame.copy()
        for box in results.boxes:
            x1,y1,x2,y2 = to_int_box(box.xyxy[0])
            cls = int(box.cls[0])
            # Assuming class 0 is license plate if trained that way
            # For demo, apply to all detections or filter by label:
            if args.mode == 'blur':
                annotated = blur_region(annotated, (x1,y1,x2,y2))
            elif args.mode == 'mask':
                annotated = mask_region(annotated, (x1,y1,x2,y2))
            else:
                annotated = pixelate_region(annotated, (x1,y1,x2,y2))

            if args.ocr:
                crop = frame[y1:y2, x1:x2]
                text = ocr_easyocr(crop)
                if not text:
                    text = ocr_tesseract(crop)
                cv2.putText(annotated, text, (x1, max(10,y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)

        cv2.imshow('Anonymized Output', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
