import numpy as np
import cv2
import os
import shutil
from pathlib import Path

def mask_to_bbox(mask):
    """Convert binary mask to bounding box
    
    Args:
        mask: binary mask (H, W)
    
    Returns:
        bbox: [x1, y1, x2, y2] or None if no object
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not rows.any() or not cols.any():
        return None
    
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    
    return [int(x1), int(y1), int(x2), int(y2)]

def bbox_to_yolo_format(bbox, img_width, img_height):
    """Convert bbox to YOLO format
    
    Args:
        bbox: [x1, y1, x2, y2]
        img_width: image width
        img_height: image height
    
    Returns:
        yolo_bbox: [x_center, y_center, width, height] normalized to 0-1
    """
    x1, y1, x2, y2 = bbox
    
    x_center = ((x1 + x2) / 2) / img_width
    y_center = ((y1 + y2) / 2) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return [x_center, y_center, width, height]

def create_yolo_label(class_id, yolo_bbox):
    """Create YOLO label string
    
    Args:
        class_id: integer class ID
        yolo_bbox: [x_center, y_center, width, height]
    
    Returns:
        label_str: "class_id x_center y_center width height"
    """
    return f"{class_id} {' '.join(map(str, yolo_bbox))}"

def split_dataset(image_files, train_ratio=0.8):
    """Split dataset into train/val
    
    Args:
        image_files: list of image filenames
        train_ratio: ratio for training set
    
    Returns:
        train_files, val_files
    """
    np.random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)
    
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    return train_files, val_files

def copy_to_yolo_structure(src_image, src_label, dest_folder, split='train'):
    """Copy files to YOLO dataset structure
    
    Args:
        src_image: source image path
        src_label: source label path
        dest_folder: destination base folder
        split: 'train' or 'val'
    """
    img_dest = os.path.join(dest_folder, 'images', split)
    label_dest = os.path.join(dest_folder, 'labels', split)
    
    os.makedirs(img_dest, exist_ok=True)
    os.makedirs(label_dest, exist_ok=True)
    
    shutil.copy(src_image, img_dest)
    shutil.copy(src_label, label_dest)