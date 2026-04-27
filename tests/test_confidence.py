import numpy as np

from bugguardian.confidence import apply_abstention


def test_apply_abstention():
    probs = np.array([[0.9, 0.1], [0.51, 0.49], [0.1, 0.9]])
    out = apply_abstention(probs, threshold=0.6)
    assert out['decision'].tolist() == ['AUTO', 'MANUAL_REVIEW', 'AUTO']
