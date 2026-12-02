import numpy as np
from PIL import Image


class ValidationTransform:
    def __init__(self, image_size: int = 224):
        self.image_size = image_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB").resize(
            (self.image_size, self.image_size),
            Image.Resampling.BICUBIC,
        )
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def get_validation_transform(image_size: int = 224):
    return ValidationTransform(image_size=image_size)
