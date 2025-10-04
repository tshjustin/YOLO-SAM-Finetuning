import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils import load_sam_model, segment_image_with_bbox, visualize_mask, save_mask
from ultralytics import YOLO

st.set_page_config(page_title="Upload & Segment", layout="wide")
st.title("Step 1: Upload Images & Generate Segments")

if 'sam_model' not in st.session_state:
    with st.spinner("Loading MobileSAM model..."):
        st.session_state.sam_model = load_sam_model()

if 'yolo_model' not in st.session_state:
    with st.spinner("Loading YOLO model..."):
        st.session_state.yolo_model = YOLO('models/base/yolo11n.pt')

st.sidebar.header("Configuration")
class_name = st.sidebar.text_input("Object Class Name", "backpack")
class_id = st.sidebar.number_input("Class ID", min_value=0, value=0, step=1)
confidence_threshold = st.sidebar.slider("YOLO Confidence", 0.0, 1.0, 0.3)

os.makedirs("data/raw_images", exist_ok=True)
os.makedirs("data/segmented/images", exist_ok=True)
os.makedirs("data/segmented/masks", exist_ok=True)
os.makedirs("data/segmented/labels", exist_ok=True)

uploaded_files = st.file_uploader(
    "Upload Images (multiple allowed)", 
    type=['png', 'jpg', 'jpeg'],
    accept_multiple_files=True
)

if uploaded_files:
    st.write(f"**{len(uploaded_files)} images uploaded**")
    
    if st.button("Process All Images"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {idx+1}/{len(uploaded_files)}: {uploaded_file.name}")
            
            image = Image.open(uploaded_file).convert('RGB')
            image_np = np.array(image)
            h, w = image_np.shape[:2]
            
            raw_path = f"data/raw_images/{uploaded_file.name}"
            cv2.imwrite(raw_path, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
            
            results = st.session_state.yolo_model.predict(
                image_np, 
                conf=confidence_threshold, 
                verbose=False
            )
            
            detection_count = 0
            label_lines = []
            
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0])
                    
                    mask = segment_image_with_bbox(
                        st.session_state.sam_model,
                        image_np,
                        [x1, y1, x2, y2]
                    )
                    
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = (x2 - x1) / w
                    height = (y2 - y1) / h
                    
                    label_lines.append(f"{class_id} {x_center} {y_center} {width} {height}")
                    
                    image_np = visualize_mask(image_np, mask)
                    
                    detection_count += 1
            
            base_name = os.path.splitext(uploaded_file.name)[0]
            seg_image_path = f"data/segmented/images/{base_name}.jpg"
            cv2.imwrite(seg_image_path, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
            
            label_path = f"data/segmented/labels/{base_name}.txt"
            with open(label_path, 'w') as f:
                f.write('\n'.join(label_lines))
            
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        status_text.text("All images processed successfully!")
        st.success(f"Processed {len(uploaded_files)} images")
        st.balloons()

if os.path.exists("data/segmented/images"):
    seg_images = os.listdir("data/segmented/images")
    st.markdown("---")
    st.subheader("Processed Images")
    st.write(f"Total segmented images: {len(seg_images)}")
    
    if seg_images:
        cols = st.columns(3)
        for idx, img_name in enumerate(seg_images[:6]):
            with cols[idx % 3]:
                img_path = f"data/segmented/images/{img_name}"
                st.image(img_path, caption=img_name, use_container_width=True)