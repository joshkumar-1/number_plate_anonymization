import argparse
from ultralytics import YOLO
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True, help='Path to .pt weights')
    parser.add_argument('--output', type=str, default='models/model.onnx', help='Output ONNX path')
    args = parser.parse_args()

    model = YOLO(args.weights)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    print(f"Exporting {args.weights} to ONNX -> {args.output} ...")
    model.export(format='onnx', imgsz=640, opset=12, simplify=True, outfile=args.output)
    print('ONNX export complete:', args.output)

if __name__ == '__main__':
    main()
