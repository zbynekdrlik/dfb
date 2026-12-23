import pytest
import torch

from dfbtrain import features as F
from dfbtrain import train
from dfbtrain.model import VoiceNet


@pytest.mark.parametrize("inputs", [1, 2])
def test_learning_in_pieces_equals_learning_at_once(inputs):
    torch.manual_seed(3)
    net = VoiceNet(16, inputs)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    examples = [torch.randn(3, 64 * 40) * level for level in (0.1, 0.08, 0.03)]

    def slopes(pieces):
        net.zero_grad()
        loss = train.learn(net, examples, window, 3.0, pieces)
        return loss, torch.cat([p.grad.flatten() for p in net.parameters()])

    (once, whole), (split, parts) = slopes(1), slopes(2)
    assert whole.abs().max() > 0
    assert split == pytest.approx(once, rel=1e-4)
    torch.testing.assert_close(parts, whole, rtol=1e-3, atol=1e-6)
