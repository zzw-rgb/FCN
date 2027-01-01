from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Dataset layout:
# data/VOCdevkit/VOC2012/
#   JPEGImages/
#   SegmentationClass/
#   ImageSets/Segmentation/train.txt
#   ImageSets/Segmentation/val.txt
DATA_ROOT = PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012"

# The sample dataset in this repo has 2 classes:
# 0 _background_
# 1 Dash
# When class_names.txt exists, train.py will read it and override this value.
NUM_CLASSES = 2
IGNORE_INDEX = 255

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 2
EPOCHS = 100
LR = 1e-4
NUM_WORKERS = 0
SEED = 42

# Set True if you want to use torchvision ResNet50 ImageNet pretrained weights.
# False is friendlier for offline learning and avoids automatic downloads.
PRETRAINED_BACKBONE = False

WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUT_DIR = PROJECT_ROOT / "img_out"
BEST_WEIGHT_NAME = "best_fcn_resnet50.pth"
LAST_WEIGHT_NAME = "last_fcn_resnet50.pth"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
