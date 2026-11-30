"""Lazy singletons so the server starts instantly and models load once."""
import threading

from .. import config

_lock = threading.Lock()
_segmenter = None
_detector = None       # custom detector (Faster R-CNN trained on the user's own labels), optional
_open_vocab = None     # open-vocabulary detector (Grounding DINO), the default pre-labeler
_state = {"segmenter": "not loaded", "open_vocab": "not loaded", "detector": "not loaded", "device": None}


def _device() -> str:
    if config.DEVICE != "auto":
        return config.DEVICE
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_segmenter():
    global _segmenter
    with _lock:
        if _segmenter is None:
            if config.FAKE_MODELS:
                from .fake import FakeSegmenter

                _segmenter = FakeSegmenter()
                _state["segmenter"] = "fake"
            else:
                from .segmenter import SamSegmenter

                _state["segmenter"] = "loading"
                _state["device"] = _device()
                _segmenter = SamSegmenter(config.SAM_MODEL_ID, _state["device"])
                _state["segmenter"] = config.SAM_MODEL_ID
        return _segmenter


def get_open_vocab():
    """Default pre-labeler: finds the project's own label names in any image (no training needed)."""
    global _open_vocab
    with _lock:
        if _open_vocab is None:
            if config.FAKE_MODELS:
                from .fake import FakeOpenVocab

                _open_vocab = FakeOpenVocab()
                _state["open_vocab"] = "fake"
            else:
                from .open_vocab import OpenVocabDetector

                _state["open_vocab"] = "loading"
                _state["device"] = _device()
                _open_vocab = OpenVocabDetector(config.OPEN_VOCAB_ID, _state["device"], config.MAX_DETECTIONS)
                _state["open_vocab"] = _open_vocab.name
        return _open_vocab


def custom_detector_available() -> bool:
    return config.FAKE_MODELS or config.FINETUNED_DETECTOR_PATH.exists()


def get_detector():
    """Optional custom detector, trained with scripts/finetune_detector.py on labels exported from the app."""
    global _detector
    with _lock:
        if _detector is None:
            if config.FAKE_MODELS:
                from .fake import FakeDetector

                _detector = FakeDetector()
                _state["detector"] = "fake"
            else:
                from .detector import TorchvisionDetector

                _state["detector"] = "loading"
                _state["device"] = _device()
                _detector = TorchvisionDetector(_state["device"], config.FINETUNED_DETECTOR_PATH)
                _state["detector"] = _detector.name
        return _detector


def warmup() -> None:
    """Called in a background thread at startup so the first click is not slow."""
    try:
        get_segmenter()
        get_open_vocab()
        if custom_detector_available():
            get_detector()
    except Exception as e:  # keep the server alive; the error surfaces on first use
        _state["segmenter"] = _state["segmenter"] if _state["segmenter"] != "loading" else f"error: {e}"
        for k in ("open_vocab", "detector"):
            _state[k] = _state[k] if _state[k] != "loading" else f"error: {e}"


def status() -> dict:
    return {**_state, "custom_available": custom_detector_available()}
