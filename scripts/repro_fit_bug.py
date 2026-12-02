"""Minimal repro: FAST's official fit() can silently corrupt held-out data.

Run from the repo root:  python -m scripts.repro_fit_bug
"""
import contextlib
import io
import numpy as np
from transformers import AutoProcessor
from src.codecs import FAST_REVISION, _fit_full_alphabet

fast = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True, revision=FAST_REVISION)
Processor = type(fast)

# Training data: 200 near-constant chunks with values in [-1, 1]
rng = np.random.default_rng(0)
train = [np.full((50, 14), c) + rng.normal(0, 0.01, (50, 14)) for c in rng.uniform(-1, 1, 200)]

official = Processor.fit(train, scale=10, vocab_size=2048)
fixed = _fit_full_alphabet(Processor, train, 10, 2048, 50, 14)

for value in (1.0, 1.05):  # 1.0 is inside the training range, 1.05 is just outside
    x = np.zeros((1, 50, 14))
    x[0, :, 6] = value
    for name, tok in (("official fit", official), ("fixed fit", fixed)):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            recon = tok.decode(tok(x), time_horizon=50, action_dim=14)
        warning = "printed an error" if printed.getvalue() else "no warning"
        print(f"value {value:<4}  {name:<12}  max error {np.abs(recon - x).max():8.2f}   ({warning})")
