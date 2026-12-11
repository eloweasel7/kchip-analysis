import matplotlib.pyplot as plt
import math
from PIL import Image
import tifffile as tif
import numpy as np
import os

def slice_tiles(image, rows, columns):
    """ Slice kchip frame into overlapping smaller tiles.
    Args:
        image (PIL Image): premerge image.
        rows (int): desired number of rows in sliced image.
        columns (int): desired number of columsn in sliced image.
    Returns:
        tile_w (float): width of image tile.
        margin (float): image margin around bounding box.
        tiles (list): contains [row, column, PIL image tile] for each tile in list.
    """
    img_w, img_h = image.size
    tile_w = math.floor(img_w / columns)
    tile_h = math.floor(img_h / rows)

    tile_size = tile_w*1.2
    margin = (tile_size-tile_w)/2

    tiles = list(range(100))

    for i in range(rows):
        for j in range(columns):
            left = i * tile_w - margin
            upper = j * tile_h - margin
            right = min((i + 1) * tile_w, img_w) + margin
            lower = min((j + 1) * tile_h, img_h) + margin
            cropped = image.crop((left, upper, right, lower))

            tiles[int(i*rows)+int(j%columns)] = [i,j,cropped]

    return tile_w, margin, tiles

def normalize_image(image_path):
    """ Sum tif z-stack and normalize brightnesses.
    Args:
        image_path (String): path to input tif to be normalized.
    Returns:
        img (PIL Image): summed and normalized image.
    """
    stack = tif.imread(image_path)

    summed = np.sum(stack, axis = 0)

    low, high = np.percentile(summed, (0, 99.9))
    clipped = np.clip(summed, low, high)
    max_val = np.max(clipped)
    normalized = (clipped*255/max_val).astype(np.uint8)
    img = Image.fromarray(normalized)
    return img


def crop_to_well(wells, image_path):
    """ Crop kchip frame to individual wells.
    Args:
        wells (DataFrame): well locations for one kchip frame.
        image_path (String): path to proper kchip frame.
    Returns:
        cropped_imgs (list): cropped well images.
    """
    image = normalize_image(image_path)

    wells_xywh = wells[['X', 'Y', 'Width', 'Height']].to_numpy()
    wells_xyxy = [[well[0] - well[2]*0.2, well[1]-well[3]*0.2, well[0]+well[2]+well[2]*0.2, well[1]+well[3]+well[3]*0.2] for well in wells_xywh]

    cropped_imgs = []
    for well in wells_xyxy:
        cropped = image.crop((well[0], well[1], well[2], well[3]))
        cropped_imgs.append(cropped)

    return cropped_imgs
