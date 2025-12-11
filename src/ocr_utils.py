import easyocr
import pytesseract

reader = easyocr.Reader(['en'], gpu=False)  # set gpu=True if available

def ocr_easyocr(img):
    try:
        res = reader.readtext(img)
        texts = [r[1] for r in res]
        return ' '.join(texts)
    except Exception as e:
        return ''

def ocr_tesseract(img):
    try:
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception:
        return ''
