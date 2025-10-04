from ultralytics import YOLO
import os
from datetime import datetime

def train_yolo_model(
    dataset_yaml="data/yolo_dataset/dataset.yaml",
    base_model="models/base/yolo11n.pt",
    epochs=50,
    imgsz=640,
    batch=16,
    device='cpu',
    project_name='custom_yolo'
):

    model = YOLO(base_model)
    
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project='runs/train',
        name=project_name,
        patience=10,
        save=True,
        plots=True,
        verbose=True
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"models/trained/{project_name}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    best_model = f"runs/train/{project_name}/weights/best.pt"
    if os.path.exists(best_model):
        import shutil
        shutil.copy(best_model, f"{output_dir}/best.pt")
        print(f"\nBest model saved to: {output_dir}/best.pt")
    
    print("Training Complete")

    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLO model')
    parser.add_argument('--dataset', default='data/yolo_dataset/dataset.yaml', help='Path to dataset.yaml')
    parser.add_argument('--model', default='models/base/yolo11n.pt', help='Base model path')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'], help='Device')
    parser.add_argument('--name', default='custom_yolo', help='Project name')
    
    args = parser.parse_args()
    
    train_yolo_model(
        dataset_yaml=args.dataset,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project_name=args.name
    )