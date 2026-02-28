import math
import random
from dataclasses import asdict

import torch
import torch.nn as nn

from config import GPT2Config

class LayerNorm(nn.Module):
	def __init__(self, n_embed, eps=1e-5):
		super().__init__()
		self.gamma = nn.Parameter(torch.ones(n_embed))
		self.beta = nn.Parameter(torch.zeros(n_embed))
		self.eps = eps

	def forward(self, x):
		"""
		x: (B, T, n_embed) shaped tensor
		"""
		mean = x.mean(dim=-1, keepdims=True)
		var = x.var(dim=-1, keepdims=True)
		x = (x - mean) / torch.sqrt(var + self.eps)
		return self.gamma * x + self.beta

class CausalSelfAttention(nn.Module):
	def __init__(self, n_embed, n_head, block_size):
		super().__init__()
	
		assert n_embed % n_head == 0, f"n_embed ({n_embed}) must be divisible by n_head ({n_head})"
	
		self.n_embed = n_embed
		self.n_head = n_head
		self.block_size = block_size
		self.d_head = n_embed // n_head

		self.c_attn = nn.Linear(n_embed, 3*n_embed) #qkv
		self.c_proj = nn.Linear(n_embed, n_embed)

		self.register_buffer(
				"bias",
				torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
			)

	def forward(self, x):
		B, T, C = x.shape # c = n_embed
		qkv = self.c_attn(x)

		q, k, v = qkv.split(C, dim=-1)
		q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2) # (B, n_head, T, d_head)
		k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2) # (B, n_head, T, d_head)
		v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2) # (B, n_head, T, d_head)
		
		# (B, n_head, T, d_head) x (B, n_head, d_head, T) -> (B, n_head, T, T)
		att = (q @ k.transpose(-2, -1)) * (1.0 / self.d_head ** 0.5)
		att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
		att = torch.softmax(att, dim=-1)
		y = att @ v # (B, n_head, T, T) x (B, n_head, T, d_head) -> (B, n_head, T, d_head)
		y = y.transpose(1, 2).contiguous().view(B, T, C)
		y = self.c_proj(y)
		return y

class MLP(nn.Module):
	def __init__(self, n_embed):
		super().__init__()
		self.fc1 = nn.Linear(n_embed, 4*n_embed)
		self.act = nn.GELU()
		self.fc2 = nn.Linear(4*n_embed, n_embed)

	def forward(self, x):
		x = self.fc1(x)
		x = self.act(x)
		x = self.fc2(x)
		return x

class TransformerBlock(nn.Module):
	def __init__(self, n_embed, n_head, block_size):
		super().__init__()
		self.ln1 = LayerNorm(n_embed)
		self.attn = CausalSelfAttention(n_embed, n_head, block_size)
		self.ln2 = LayerNorm(n_embed)
		self.mlp = MLP(n_embed)

	def forward(self, x):
		x = x + self.attn(self.ln1(x))
		x = x + self.mlp(self.ln2(x))
		return x

class GPT2(nn.Module):
	def __init__(self, vocab_size, n_embed, n_head, n_layer, block_size):
		super().__init__()

		self.transfomer = nn.ModuleDict({
				'wte': nn.Embedding(vocab_size, n_embed),
				'wpe': nn.Embedding(block_size, n_embed),
				'h': nn.ModuleList([
						TransformerBlock(n_embed, n_head, block_size)
						for _ in range(n_layer)
					]),
				'ln_f': LayerNorm(n_embed)
			})

		self.lm_head = nn.Linear(n_embed, vocab_size, bias=False)
		self.transfomer['wte'].weight = self.lm_head.weight

		self.apply(self._init_weights)

	def _init_weights(self, module):
		if isinstance(module, nn.Linear):
			torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
			if module.bias is not None:
				torch.nn.init.zeros_(module.bias)
		elif isinstance(module, nn.Embedding):
			torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

	def forward(self, idx):
		"""
		idx: (B, T) tokenized input
		"""
		B, T = idx.shape
		tok_embed = self.transfomer['wte'](idx)
		pos_embed = self.transfomer['wpe'](torch.arange(T, device=idx.device))
		x = tok_embed + pos_embed

		for block in self.transfomer['h']:
			x = block(x)

		x = self.transfomer['ln_f'](x)
		logits = self.lm_head(x)
		return logits

if __name__ == '__main__':
	config = GPT2Config()
	model = GPT2(**asdict(config))
	num_el = sum(param.numel() for param in model.parameters())
	print(f"Total params in model: {num_el:,}")