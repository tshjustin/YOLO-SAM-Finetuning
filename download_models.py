import urllib.request
import os

def download_file(url, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if os.path.exists(filepath):
        print(f"[SKIP] {filepath} already exists")
        return
    
    print(f"[DOWNLOAD] {filepath}")
    urllib.request.urlretrieve(url, filepath)
    print(f"[DONE] {filepath}")

if __name__ == "__main__":
    
    download_file(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "models/base/yolo11n.pt"
    )
    
    download_file(
        "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
        "models/base/mobile_sam.pt"
    )
    