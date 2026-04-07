# TransformerBlock
import math
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.nn import functional as F


def linear_init_layers(layer):
  dim = layer.in_features
  bias_bound = 1.0 / math.sqrt(dim)
  if hasattr(layer, 'bias'):
      if layer.bias is not None:
          nn.init.uniform_(layer.bias, a=-bias_bound, b=bias_bound)

  negative_slope = math.sqrt(5)
  gain = math.sqrt(2.0 / (1 + negative_slope**2))
  std = gain / math.sqrt(dim)
  weight_bound = math.sqrt(3.0) * std
  nn.init.uniform_(layer.weight, a=-weight_bound, b=weight_bound)


class PositionalEncoding(nn.Module):
  def __init__(self, max_seq_len, d_model):

    super(PositionalEncoding, self).__init__()

    pe = torch.zeros(max_seq_len, d_model)

    position = torch.arange(0,max_seq_len).unsqueeze(1)
    base = torch.ones(d_model//2).fill_(10000)
    pow_term = torch.arange(0, d_model, 2) / torch.tensor(d_model,dtype=torch.float32)
    div_term = torch.pow(base,pow_term)

    pe[:, 0::2] = torch.sin(position / div_term)
    pe[:, 1::2] = torch.cos(position / div_term)

    pe = pe.unsqueeze(0)

    # register_buffer: set as non-trainable layer but can check in state_dict
    self.register_buffer('positional_encoding', pe)

  def forward(self, x):
    return x + Variable(self.positional_encoding[:, :x.size(1)], requires_grad=False)


class NormInitializer():
    def __init__(self, hidden_dim):
        # init_scale: d_model^-0.5 from https://tunz.kr/post/4
        self.init_scale = 1 / np.sqrt(hidden_dim)

    def __call__(self, m):
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(mean=0.0, std=self.init_scale)
            m.bias.data.zero_()

        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_(mean=0.0, std=self.init_scale)



class LinearPredictionHead(nn.Module):
  def __init__(self, d_model, d_out):
    super().__init__()
    self.head = nn.Sequential(
      nn.Linear(d_model, d_model),
      GELU(),
      nn.Linear(d_model, d_out),
    )

  def forward(self, x, candidates=None): # return logit
    x = self.head(x)  # batch_size x d_out
    if candidates is not None:
      x = x.gather(1, candidates)  # batch_size x num_candidates
    return x


class NoneLinearPredictionHead(nn.Module):
  def __init__(self, d_model, d_out):
    super().__init__()
    self.head = nn.Sequential(
      nn.Linear(d_model, d_model),
      GELU(),
      nn.Linear(d_model, d_out),
      nn.Sigmoid()
    )

  def forward(self, x, candidates=None): # return logit
    x = self.head(x)  # batch_size x d_out
    if candidates is not None:
      x = x.gather(1, candidates)  # batch_size x num_candidates
    return x


class GELU(nn.Module):
  def forward(self, x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LayerNorm(nn.Module):
  "Construct a layernorm module"
  def __init__(self, features, eps=1e-6):
    super(LayerNorm, self).__init__()
    self.a_2 = nn.Parameter(torch.ones(features))
    self.b_2 = nn.Parameter(torch.zeros(features))
    self.eps = eps

  def forward(self, x):
    mean = x.mean(-1, keepdim=True)
    std = x.std(-1, keepdim=True)
    return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
  def __init__(self, d_model, dropout=0.1):
    super().__init__()
    self.ln_norm = LayerNorm(d_model)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x, sublayer):
    # Pre-LN is utilized as suggested in https://arxiv.org/pdf/2002.04745.pdf
    sub_output = sublayer(self.ln_norm(x))
    if isinstance(sub_output, tuple):
      sub_output, rest = sub_output[0], sub_output[1:]
      output = x + self.dropout(sub_output)
      return (output, *rest)
    else:
      return x + self.dropout(sub_output)


class PositionwiseFeedForward(nn.Module):
  def __init__(self, d_model, d_ff, dropout=0.1):
    super(PositionwiseFeedForward, self).__init__()
    self.w1 = nn.Linear(d_model, d_ff)
    self.w2 = nn.Linear(d_ff, d_model)
    self.activation = GELU()
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    x = self.w1(x)
    x = self.activation(x)
    x = self.dropout(x)
    x = self.w2(x)

    return x


class MultiHeadedAttention(nn.Module):
  def __init__(self, heads, d_model, dropout=0.2):
    super(MultiHeadedAttention, self).__init__()
    assert d_model % heads == 0

    # We assume d_v always equals d_k
    self.h = heads
    self.d_k = d_model // heads
    self.scale = 1 / (self.d_k ** 0.5)

    self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
    self.output_layer = nn.Linear(d_model, d_model)
    self.dropout = nn.Dropout(p=dropout)

    # self.reset_parameters()

  def reset_parameters(self):
    for l in self.linear_layers:
      linear_init_layers(l)

  def attention(self, query, key, value, mask=None):
    scores = torch.matmul(query, key.transpose(-2, -1))
    scores = scores * self.scale
    if mask is not None:
      scores.masked_fill(mask==0, -1e9)

    p_attn = F.softmax(scores, dim=-1)
    # dropout to normalize attention weights
    p_attn = self.dropout(p_attn)
    x = torch.matmul(p_attn, value)

    return x, p_attn

  def forward(self, query, key, value, mask=None):
    batch_size = query.size(0)

    # B * L * D -- > B * h * L * d_k
    query, key, value = [l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
                         for l, x in zip(self.linear_layers, (query, key, value))]

    x, p_attn = self.attention(query, key, value, mask=mask)

    # B * h * L * d_k --> B * L * D
    x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
    x = self.output_layer(x)

    return x, p_attn


class TransformerBlock(nn.Module):
  def __init__(self, conf):
    super().__init__()
    attn_heads = conf.model.num_heads
    hidden = conf.model.hidden_dim
    feed_forward_hidden = 4 * hidden  # inverted bottleneck architecture
    attn_drop = conf.model.attn_drop
    dropout = attn_drop
    self.attention = MultiHeadedAttention(heads=attn_heads, d_model=hidden, dropout=attn_drop)
    self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden, dropout=dropout)
    self.input_sublayer = SublayerConnection(d_model=hidden, dropout=dropout)
    self.output_sublayer = SublayerConnection(d_model=hidden, dropout=dropout)

  def forward(self, x, attn_mask=None):
    x, p_attn = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x, mask=attn_mask))
    x = self.output_sublayer(x, self.feed_forward)
    return x, p_attn
