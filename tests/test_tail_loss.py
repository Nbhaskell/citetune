"""The tail-only loss must equal the usual shifted next-token loss."""

import torch

from citetune.train.sft import tail_loss


def full_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
    )


def test_tail_loss_equals_full_loss_when_labels_are_at_the_end() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 12, 7)
    labels = torch.full((1, 12), -100)
    labels[0, 8:] = torch.randint(0, 7, (4,))  # the reply: the last 4 tokens
    first = 8
    keep = 12 - first + 1
    tail = tail_loss(logits[:, -keep:], labels)
    assert torch.allclose(tail, full_loss(logits, labels))


def test_num_items_gives_a_sum_over_all_accumulated_tokens() -> None:
    torch.manual_seed(1)
    logits = torch.randn(1, 6, 5)
    labels = torch.tensor([[-100, -100, -100, 1, 2, 3]])
    mean = tail_loss(logits[:, -4:], labels)
    assert torch.allclose(tail_loss(logits[:, -4:], labels, num_items=6), mean * 3 / 6)
