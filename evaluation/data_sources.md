# Data and model sources
- LISA Traffic Light Dataset - Jensen, Philipsen, Mogelmose, Moeslund, Trivedi, "Vision for Looking at Traffic Lights:
  Issues, Survey, and Perspectives", IEEE T-ITS 2016. Kaggle mirror: mbornoe/lisa-traffic-light-dataset.
  Academic / non-commercial use. A commercial version would need licensed or self-collected data.
- CCF BDCI 2021 traffic-light dataset (dash-cam photos, 9 light types incl. crosswalk signals, colour labels).
  Kaggle mirror: wjybuqi/traffic-light-detection-dataset. Competition / research use; random 70/15/15 split by image.
- YOLOv8n (Ultralytics, AGPL-3.0), COCO-pretrained, class 9 "traffic light". Used without fine-tuning.
- MobileNetV2 (Sandler et al., CVPR 2018), torchvision ImageNet weights (IMAGENET1K_V2), fine-tuned here.
- Split: LISA test sequences (daySequence1/2, nightSequence1/2) held out; validation = whole clips; every 3rd frame kept.
