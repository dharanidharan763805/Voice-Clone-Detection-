"""DeepFake voice detection package."""
# pylibsrtp (pulled in by streamlit-webrtc -> aiortc) segfaults on import if
# TensorFlow was loaded first (native-library clash). Detector / train_cnn import
# TensorFlow lazily, so make sure pylibsrtp is loaded *before* any of that happens.
try:
    import pylibsrtp  # noqa: F401
except Exception:      # not installed -> live mic simply falls back (WEBRTC_OK=False)
    pass
