import os
import shutil
import yaml
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from utils import split_dataset

def prepare_yolo_dataset(
    segmented_dir="data/segmented",
    output_dir="data/yolo_dataset",
    train_ratio=0.8,
    class_names=None
):
    if class_names is None:
        class_names = ['object']
    
    print("Preparing YOLO dataset...")
    print("-" * 50)
    
    for split in ['train', 'val']:
        os.makedirs(f"{output_dir}/images/{split}", exist_ok=True)
        os.makedirs(f"{output_dir}/labels/{split}", exist_ok=True)
    
    images_dir = f"{segmented_dir}/images"
    labels_dir = f"{segmented_dir}/labels"
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if not image_files:
        print("No images found in segmented directory!")
        return
    
    print(f"Found {len(image_files)} images")
    
    train_files, val_files = split_dataset(image_files, train_ratio)
    
    print(f"Train: {len(train_files)} | Val: {len(val_files)}")
    
    for split, files in [('train', train_files), ('val', val_files)]:
        for img_file in files:
            base_name = os.path.splitext(img_file)[0]
            
            src_img = f"{images_dir}/{img_file}"
            dst_img = f"{output_dir}/images/{split}/{img_file}"
            shutil.copy(src_img, dst_img)
            
            src_label = f"{labels_dir}/{base_name}.txt"
            dst_label = f"{output_dir}/labels/{split}/{base_name}.txt"
            
            if os.path.exists(src_label):
                shutil.copy(src_label, dst_label)
            else:
                print(f"Warning: Label not found for {img_file}")
    
    dataset_config = {
        'path': os.path.abspath(output_dir),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(class_names),
        'names': class_names
    }
    
    yaml_path = f"{output_dir}/dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    print(f"Dataset configuration saved to: {yaml_path}")
    print("-" * 50)
    print("YOLO dataset ready for training!")
    
    return yaml_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare YOLO dataset')
    parser.add_argument('--class-names', nargs='+', default=['backpack'], help='Class names')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Train/val split ratio')
    
    args = parser.parse_args()
    
    prepare_yolo_dataset(
        class_names=args.class_names,
        train_ratio=args.train_ratio
    )