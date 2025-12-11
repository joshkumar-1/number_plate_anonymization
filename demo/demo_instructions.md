# Demo Instructions - Number Plate Anonymization

1. Train a license plate detector or use an existing YOLOv8 weights named `best.pt` at `runs/detect/train/weights/`.
2. Place a test video in the repo root called `test_video.mp4` or use `--source 0` for webcam.
3. Run the anonymization script:
   ```bash
   python src/anonymize_video.py --weights runs/detect/train/weights/best.pt --source test_video.mp4 --mode blur --ocr
   ```
4. Press 'q' to stop.

Tips:
- If EasyOCR is slow, run with GPU enabled or use pytesseract for faster but less robust OCR.
- To produce an output video file, modify the script to write frames to a VideoWriter.
