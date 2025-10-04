from ultralytics import YOLO
import cv2
import argparse
import os

def run_inference(
    model_path,
    source='0',
    conf=0.5,
    save=False,
    show=True
):
    """Run real-time inference with trained YOLO model
    
    Args:
        model_path: path to trained YOLO model (.pt file)
        source: video source ('0' for webcam, or path to video/image)
        conf: confidence threshold
        save: save output video
        show: display output
    """
    
    print("Starting YOLO Inference")
    print("=" * 50)
    print(f"Model: {model_path}")
    print(f"Source: {source}")
    print(f"Confidence: {conf}")
    print("=" * 50)
    print("Press 'q' to quit\n")
    
    model = YOLO(model_path)
    
    if source.isdigit():
        source = int(source)
        is_webcam = True
    else:
        is_webcam = False
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open source {source}")
        return
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) if not is_webcam else 30
    
    if save:
        output_path = 'output_inference.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"Saving output to: {output_path}")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        results = model.predict(
            frame,
            conf=conf,
            verbose=False
        )
        
        annotated_frame = results[0].plot()
        
        detections = results[0].boxes
        if len(detections) > 0:
            print(f"Frame {frame_count}: {len(detections)} objects detected")
        
        if show:
            cv2.imshow('YOLO Inference', annotated_frame)
        
        if save:
            out.write(annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    if save:
        out.release()
    if show:
        cv2.destroyAllWindows()
    
    print(f"\nProcessed {frame_count} frames")
    print("Inference complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run YOLO inference')
    parser.add_argument('--model', required=True, help='Path to trained model (.pt)')
    parser.add_argument('--source', default='0', help='Video source (0 for webcam, or path)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', help='Save output video')
    parser.add_argument('--no-show', action='store_true', help='Do not display output')
    
    args = parser.parse_args()
    
    run_inference(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        save=args.save,
        show=not args.no_show
    )