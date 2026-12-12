"""Check the live firmware's C++ log-mel (deploy/esp32_kws/main/frontend.h) on the PC:
  1. against torchaudio via kws.data.LogMel, on synthetic audio
  2. end to end on Windows text-to-speech keywords: C++ features -> the float ONNX model
Needs .venv-mic (torchaudio) plus `pip install ziglang onnxruntime`.
usage: python scripts/test_frontend.py <folder with word.wav files, 16 kHz mono>
"""
import ctypes, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kws.data import LogMel

d = Path(tempfile.mkdtemp())
(d / "f.cpp").write_text('#include "frontend.h"\nextern "C" __declspec(dllexport) void mel(const float*x,float*o){'
                         'static bool k=false; if(!k){frontend::init();k=true;} frontend::compute(x,o);}')
subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O2", "-shared", "-target", "x86_64-windows-gnu",
                "-I", str(ROOT / "deploy/esp32_kws/main"), str(d / "f.cpp"), "-o", str(d / "f.dll")], check=True)
lib = ctypes.CDLL(str(d / "f.dll"))
P = ctypes.POINTER(ctypes.c_float)


def mel(x):
    x = np.ascontiguousarray(x, np.float32)
    o = np.zeros((40, 101), np.float32)
    lib.mel(x.ctypes.data_as(P), o.ctypes.data_as(P))
    return o


t = np.arange(16000) / 16000
rng = np.random.default_rng(0)
ref = LogMel()
for name, x in {"noise": rng.normal(0, 0.05, 16000), "chirp": 0.3 * np.sin(2 * np.pi * (100 * t + 3500 * t**2)),
                "quiet noise": rng.normal(0, 1e-4, 16000)}.items():
    r = ref(torch.tensor(x, dtype=torch.float32)[None])[0, 0].numpy()
    e = np.abs(mel(x) - r)
    print(f"{name:12s} max diff {e.max():.5f}  mean {e.mean():.6f}")

L = ["silence", "unknown", "down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes"]
s = ort.InferenceSession(str(ROOT / "deploy/onchip/bcresnet-2/bcresnet-2.onnx"))
iname = s.get_inputs()[0].name
for f in sorted(Path(sys.argv[1]).glob("*.wav")) if len(sys.argv) > 1 else []:
    w = wave.open(str(f))
    assert w.getframerate() == 16000
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
    nz = np.flatnonzero(np.abs(a) > 0.02)
    mid = (nz[0] + nz[-1]) // 2
    a = np.pad(a, 16000) + rng.normal(0, 3e-4, len(a) + 32000)
    x = a[mid + 8000: mid + 24000]
    x = x - x.mean()
    x = x * 0.0641 / np.sqrt((x**2).mean())
    q = s.run(None, {iname: mel(x)[None, None]})[0][0]
    q = np.exp(q - q.max()); q /= q.sum()
    print(f"{f.stem:16s} -> {L[q.argmax()]:8s} {q.max():.2f}")
