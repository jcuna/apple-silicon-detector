"""Optional direct execution of the full CoreML program for the staged YOLO worker."""

import ctypes as c
import hashlib
import logging
import mmap
import os
import weakref
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)
INPUT = (1, 3, 640, 640)
OUTPUT = (1, 84, 8400)


def compiled_program(model):
    # Each staged release has an initially empty cache. Reject ambiguous caches,
    # partial graph exports and caches belonging to another model path.
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (model.parent / "yolo.sha256").read_text().strip() != digest:
        raise ValueError("YOLO weights changed since staging")
    packages = list((model.parent / "cache").glob("*/*/model/compiled_model.mlmodelc"))
    if len(packages) != 1:
        raise ValueError("Expected a single compiled CoreML program")
    package = packages[0]
    source = package.parents[2] / "model.txt"
    if source.read_text().strip() != str(model):
        raise ValueError("CoreML cache belongs to a different model")
    return package


class CoreML:
    def __init__(self, package):
        lib = c.CDLL(str(Path(__file__).with_suffix(".dylib")))
        lib.yolo_open.argtypes = [c.c_char_p]
        lib.yolo_open.restype = c.c_void_p
        lib.yolo_close.argtypes = [c.c_void_p]
        lib.yolo_close.restype = None
        lib.yolo_predict.argtypes = [
            c.c_void_p,
            np.ctypeslib.ndpointer(
                np.float32, shape=INPUT, flags="C_CONTIGUOUS, ALIGNED"
            ),
            np.ctypeslib.ndpointer(
                np.float32, shape=OUTPUT, flags="C_CONTIGUOUS, ALIGNED, WRITEABLE"
            ),
        ]
        lib.yolo_predict.restype = c.c_int
        self.handle = lib.yolo_open(os.fsencode(package))
        if not self.handle:
            raise RuntimeError("Cannot load a compatible full float32 YOLO program")
        weakref.finalize(self, lib.yolo_close, self.handle)
        self.predict = lib.yolo_predict

    def run(self, pixels):
        # CoreML prefers a page-aligned caller-provided output backing.
        count = int(np.prod(OUTPUT))
        page = mmap.PAGESIZE // 4
        storage = np.empty(count + page, np.float32)
        offset = -(storage.ctypes.data // 4) % page
        result = storage[offset : offset + count].reshape(OUTPUT)
        status = self.predict(self.handle, pixels, result)
        if status:
            raise RuntimeError(f"CoreML prediction failed ({status})")
        if not np.isfinite(result).all():
            raise ValueError("Non-finite CoreML prediction")
        return result


class NativeYolo:
    """Keep the reference session ready for immediate same-request recovery."""

    def __init__(self, reference, model):
        self.last_native = False
        self.reference = reference
        self.native = CoreML(compiled_program(model))
        rng = np.random.default_rng(5)
        for pixels in (
            np.zeros(INPUT, np.float32),
            rng.random(INPUT, dtype=np.float32),
        ):
            (expected,) = reference.run(None, {"images": pixels})
            output = self.native.run(pixels)
            if (
                expected.dtype != np.float32
                or expected.shape != OUTPUT
                or not np.isfinite(output).all()
                or expected.tobytes() != output.tobytes()
            ):
                raise ValueError("CoreML startup parity check failed")

    def get_inputs(self):
        return self.reference.get_inputs()

    def run(self, names, inputs):
        self.last_native = False
        pixels = inputs.get("images")
        if (
            self.native is not None
            and names is None
            and len(inputs) == 1
            and isinstance(pixels, np.ndarray)
            and pixels.shape == INPUT
            and pixels.dtype == np.float32
            and pixels.flags.c_contiguous
            and pixels.flags.aligned
        ):
            try:
                output = self.native.run(pixels)
                self.last_native = True
                return [output]
            except Exception:
                logger.exception("CoreML prediction failed, reverting to ONNX Runtime")
                self.native = None
        return self.reference.run(names, inputs)
