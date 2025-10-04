### Transfer learning to domain specific objects of Object-Detection Models 

The goal of the project is to perform transfer learning to a specific set of objects that are out-of-distribution (OOD). 

To finetune the YOLO-V8 model, we made use of `Segmentation Models` to create labelled masks that are typically costly to curate, and the embeddings are then stored in a trainable format for the finetuning of YOLO-Small models


### Control Flow 

1. User uploads domain specific data via the streamlit app 

2. `SAM` model performs segmentation and stores the result inside `data/`

3. For the finetuning of the YOLO-Model, run `train_yolo.py` to perform finetuning


### Setup 
```
python -m venv venv (3.12)

pip install -r requirements.txt 

python download_models.py

streamlit run scripts/upload_segment.py
```