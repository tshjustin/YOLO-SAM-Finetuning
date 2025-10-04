import torch
import numpy as np
import cv2
from mobile_sam import sam_model_registry, SamPredictor

def load_sam_model(checkpoint_path="models/base/mobile_sam.pt"):
    """Load MobileSAM model"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_type = "vit_t"
    
    mobile_sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    mobile_sam.to(device=device)
    mobile_sam.eval()
    
    predictor = SamPredictor(mobile_sam)
    return predictor

def segment_image_with_bbox(predictor, image, bbox):
    """Segment image using bounding box
    
    Args:
        predictor: SAM predictor model
        image: numpy array (H, W, 3)
        bbox: [x1, y1, x2, y2]
    
    Returns:
        mask: binary mask (H, W)
    """
    predictor.set_image(image)
    
    input_box = np.array(bbox)
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box[None, :],
        multimask_output=False,
    )
    
    return masks[0]

def segment_image_auto(predictor, image):
    """Auto-segment image (find all objects)
    
    Args:
        predictor: SAM predictor model
        image: numpy array (H, W, 3)
    
    Returns:
        masks: list of binary masks
    """
    predictor.set_image(image)
    
    from mobile_sam import SamAutomaticMaskGenerator
    mask_generator = SamAutomaticMaskGenerator(predictor.model)
    masks = mask_generator.generate(image)
    
    return masks

def visualize_mask(image, mask, color=(0, 255, 0), alpha=0.5):
    """Overlay mask on image
    
    Args:
        image: numpy array (H, W, 3)
        mask: binary mask (H, W)
        color: RGB tuple
        alpha: transparency
    
    Returns:
        annotated_image: numpy array
    """
    annotated = image.copy()
    annotated[mask] = annotated[mask] * (1 - alpha) + np.array(color) * alpha
    return annotated.astype(np.uint8)

def save_mask(mask, filepath):
    """Save mask as image"""
    mask_img = (mask * 255).astype(np.uint8)
    cv2.imwrite(filepath, mask_img)