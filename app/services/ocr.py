from functools import lru_cache

from rapidocr_onnxruntime import RapidOCR


@lru_cache
def get_ocr_engine():
    return RapidOCR()


def ocr_image(image_path: str) -> str:
    engine = get_ocr_engine()
    result, _ = engine(image_path)

    if not result:
        return ""

    lines = []
    for item in result:
        if len(item) >= 2:
            text = str(item[1]).strip()
            if text:
                lines.append(text)

    return "\n".join(lines)