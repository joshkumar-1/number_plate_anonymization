import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/datasets_plate.yaml')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()

    model = YOLO('yolov8n.pt')
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=16, workers=4)

if __name__ == '__main__':
    main()
