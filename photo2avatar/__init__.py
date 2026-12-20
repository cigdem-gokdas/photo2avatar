"""photo2avatar: one photo in, a rigged, talking 3D avatar out."""

import os

# quiet MediaPipe / TFLite (glog) INFO lines; must be set before mediapipe is imported
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

__version__ = "0.1.0"
