# modules/soap_detector.py
import os
import numpy as np
import cv2
import tensorflow as tf

# Silence TF logs early
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Input, Conv2D
from tensorflow.keras.utils import custom_object_scope

# Fix for legacy models saved with "DTypePolicy"
def dtype_policy_fix(config=None, *args, **kwargs):
    # Always map old serialized dtype policies to a valid float32 policy
    return tf.keras.mixed_precision.Policy("float32")

class SoapDetector:
    """
    Classifies whether 'soap/foam is present' in a frame region.
    Returns a probability in [0, 1].
    Simple temporal smoothing is included to avoid flicker.
    """
    def __init__(self, model_path="models/soap/foam_water_model.h5", smoothing=5, threshold=0.6):
        with custom_object_scope({
            "InputLayer": Input,
            "Conv2D": Conv2D,
            "DTypePolicy": dtype_policy_fix,
        }):
            self.model = load_model(model_path, compile=False)

        # Extract input dimensions
        _, self.h, self.w, self.c = self.model.input_shape
        if self.c is None:
            self.c = 3
        self.threshold = float(threshold)
        self.buffer = []
        self.smoothing = int(smoothing)

    def _preprocess(self, roi_bgr):
        img = cv2.resize(roi_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def predict_proba(self, roi_bgr):
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0
        x = self._preprocess(roi_bgr)
        y = self.model.predict(x, verbose=0)
        if y.ndim == 2 and y.shape[1] == 2:  # [p_no_soap, p_soap]
            p_soap = float(y[0, 1])
        else:  # single neuron output
            p_soap = float(y.ravel()[0])
        # temporal smoothing
        self.buffer.append(p_soap)
        if len(self.buffer) > self.smoothing:
            self.buffer.pop(0)
        return sum(self.buffer) / len(self.buffer)

    def is_soap_present(self, roi_bgr):
        return self.predict_proba(roi_bgr) >= self.threshold
