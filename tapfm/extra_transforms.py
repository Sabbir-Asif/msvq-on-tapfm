"""Tile augmentations used by utils_tapfm.SlideSequentialDataset."""
import random

from PIL import ImageFilter


class RandomRectRotation(object):
    """Randomly rotates the given PIL.Image to 0,90,180,270 degrees. Each angle is equally probable
    """

    def __call__(self, img):
        angs=[0,90,180,270]
        ang=random.choice(angs)
        if ang!=0:
            return img.rotate(ang,expand=True)
        return img


class GaussianBlur(object):
    """
    In 50% of cases will blur the image with a Gaussian kernel.

    """
    def __init__(self, radmax=0.8):
        self.radmax = radmax

    def __call__(self, img):
        if random.uniform(0, 1) > 0.5:
            radius = random.uniform(0.1, self.radmax)
            img = img.filter(ImageFilter.GaussianBlur(radius))
        return img
