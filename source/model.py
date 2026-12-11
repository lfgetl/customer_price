import torch
import torch.nn as nn
from transformers import AutoModel

class EncoderModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, ids, attention_mask):
        h = self.enc(input_ids=ids, attention_mask=attention_mask).last_hidden_state
        lo = self.head(h).float()
        return lo[..., 0], lo[..., 1]

def custom_loss(logits, correct, allowed):
    lg = logits.masked_fill(~allowed, -1e9)
    return (torch.logsumexp(lg, -1) - torch.logsumexp(lg.masked_fill(~correct, -1e9), -1)).mean()
