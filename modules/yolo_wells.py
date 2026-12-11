import quilt as quilt
import os
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torchvision.ops as ops
import pandas as pd
import torch


def initialize_wells(folder_path, weights):
    """ Locate wells across kchip.
    Args:
        folder_path (String): path to premerge images folder.
        weights (String): path to best YOLOv8 weights.
    Returns:
        all_wells (DataFrame): X coord, Y coord, width, height, label, frame x index, and frame y index for each well.
    """
    #find wells for each image in folder
    all_views = []
    for image_name in os.listdir(folder_path):
        if 'premerge' in image_name:
            image = quilt.normalize_image(f'{folder_path}/{image_name}')
            idx, idy = image_name.split('_')[3:]
            wells = find_wells(image, weights, f"{idx}, {idy[:-4]}")
            df = pd.DataFrame(wells)
            df['IndexX'] = int(idx)
            df['IndexY'] = int(idy[:-4])
            all_views.append(df)
    #consolidate into one df
    all_wells = pd.concat(all_views)
    return all_wells

#also ignore this i was doing testing here
def initialize_wells_4_3(folder_path, weights, config):
    """ Locate wells across kchip.
    Args:
        folder_path (String): path to premerge images folder.
        weights (String): path to best YOLOv8 weights.
    Returns:
        all_wells (DataFrame): X coord, Y coord, width, height, label, frame x index, and frame y index for each well.
    """
    #find wells for each image in folder
    all_views = []
    for image_name in os.listdir(folder_path):
        if config['image']['names']['premerge'] in image_name:
            image = quilt.normalize_image(f'{folder_path}/{image_name}')
            idx, idy = image_name.split('_')[2:]
            wells = find_wells(image, weights, f"{idx}, {idy[:-4]}")
            df = pd.DataFrame(wells)
            df['IndexX'] = int(idx)
            df['IndexY'] = int(idy[:-4])
            all_views.append(df)
    #consolidate into one df
    all_wells = pd.concat(all_views)
    return all_wells

def find_wells(image, weights, image_index):
    """ Identify wells in kchip frames.
    Args:
        image (PIL Image): image that will be analyzed.
        weights (String): path to best YOLOv8 weights.
        image_index (String): indices of image frame.
    Returns:
        boxes_no_overlap (DataFrame): X coord, Y coord, width, height, and label for each well.
    """
    #tile image and identify wells in image
    tile_size, margin, images = quilt.slice_tiles(image, 10, 10)
    model = YOLO(weights)
    bounding_boxes = []

    for row, column, img in images:
        results = model.predict(img, verbose = False)

        for result in results:
            #remove identified overlapping boxes (keeps based on confidence score)
            labels = result.boxes.cls
            boxes = result.boxes.xyxy
            conf = result.boxes.conf
            keep_indices = ops.nms(boxes, conf, iou_threshold=0.3)
            good_boxes = [boxes[i] for i in keep_indices]
            good_labels = [labels[i] for i in keep_indices]
            counter = 1

            #merge tiles
            for i in range(len(good_boxes)):
                start_x = row*tile_size
                start_y = column*tile_size
                bounding_boxes.append([float(good_boxes[i][0]) - margin + start_x, float(good_boxes[i][1]) - margin + start_y, float(good_boxes[i][2]-good_boxes[i][0]), float(good_boxes[i][3]-good_boxes[i][1]), int(good_labels[i]), counter])
                counter += 1

    boxes_df = pd.DataFrame(bounding_boxes, columns = ['X', 'Y', 'Width', 'Height', 'Type', 'Well_ID'])

    boxes_no_overlap = noverlap(boxes_df)

    print(f'{boxes_no_overlap.shape[0]} wells in {image_index}')

    return boxes_no_overlap

def noverlap(boxes_df):
    """ Removes overlapping well bounding boxes on tile seams.
    Args:
        boxes_df (DataFrame): X coord, Y coord, width, height, and label for all detected wells in one frame.
    Returns:
        boxes_noverlap (DataFrame): X coord, Y coord, width, height, and label for each well, without overlapping boxes.
    """
    #filter for size
    boxes_df_larger = boxes_df.query("Width > 18 and Height > 35")

    #removes overlapping bounding boxes(keeps box with largest area)
    boxes_xywh = boxes_df_larger[['X', 'Y', 'Width', 'Height']].to_numpy()
    boxes_xyxy = torch.tensor([[box[0], box[1], box[0] + box[2], box[1] + box[3]] for box in boxes_xywh])
    areas = torch.tensor([box[2] * box[3] for box in boxes_xywh])
    noverlap = ops.nms(boxes_xyxy, areas, iou_threshold=0.3).tolist()
    boxes_noverlap = boxes_df_larger.iloc[noverlap]

    return boxes_noverlap
