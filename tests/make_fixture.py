#!/usr/bin/env python3
"""Writes fixtures/mel.txt: every tenth frame of transformers' features (without dither) of the signal in
cohere_transcribe_test.cpp.

  python3 tests/make_fixture.py MODEL_DIR    (needs transformers and torch)
"""

import pathlib
import sys

import numpy as np
from transformers import AutoProcessor

t = np.arange(20800) / 16000
x = (0.3 * np.sin(2 * np.pi * (200 + 1500 * t) * t) + 0.05 * np.sin(2 * np.pi * 3100 * t)) * (0.2 + np.sin(5 * t) ** 2)
extractor = AutoProcessor.from_pretrained(sys.argv[1]).feature_extractor
extractor.dither = 0.0
mel = extractor(x.astype(np.float32), sampling_rate=16000, return_tensors="np")
frames = int(mel["attention_mask"].sum())
out = pathlib.Path(__file__).parent / "fixtures" / "mel.txt"
out.parent.mkdir(exist_ok=True)
np.savetxt(out, mel["input_features"][0, :frames:10], fmt="%.4f")
print(frames, "frames")
