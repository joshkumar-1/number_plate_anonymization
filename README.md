# Number Plate Detection & Anonymization

Real-time license plate detection → OCR → anonymization pipeline.
Designed for edge deployment and privacy-preserving video outputs.

## Features
- YOLOv8-based plate detector (training scaffold)
- OCR using EasyOCR / Tesseract (switchable)
- Mask / blur / pixelate anonymization options
- Real-time webcam & video processing
- ONNX export scaffold & TensorRT tips
- Dockerfile for inference container

## Quickstart
1. Create virtualenv and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Place video or connect a webcam, then run:
   ```bash
   python src/anonymize_video.py --weights runs/detect/train/weights/best.pt --source 0 --mode blur
   ```
3. To OCR and log detections:
   ```bash
   python src/anonymize_video.py --weights runs/detect/train/weights/best.pt --source test_video.mp4 --ocr --mode mask
   ```

## Repo structure
```
number_plate_anonymization/
├── README.md
├── requirements.txt
├── LICENSE
├── data/
│   └── sample_images/
├── src/
│   ├── train_plate_detector.py
│   ├── anonymize_video.py
│   ├── ocr_utils.py
│   └── utils.py
├── models/
└── demo/
    └── demo_instructions.md
```

## Notes
- If you don't have a trained detector, use a pre-trained YOLOv8 model for `car` or `license plate` available online or fine-tune on a small dataset.
- EasyOCR works well but requires additional language models; Tesseract is an alternative.
- For production edge deployment, export to ONNX and optimize with TensorRT (NVIDIA Jetson/Xavier).


## Demo Assets
- `demo/assets/demo_animation.gif` : small placeholder GIF demonstrating detection flow.
- `data/sample_images/` : sample placeholder images for quick tests.

## Scripts
- `git_push.sh YOUR_GITHUB_USERNAME` : create repo and push to GitHub.
- `src/export_onnx.py` : export PyTorch .pt to ONNX (Ultralytics model.export wrapper).
- `src/onnx_to_tensorrt.py` : TensorRT conversion instructions and trtexec commands for Jetson.
