import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from config import DatasetConfig

config = DatasetConfig()

def preprocess_dataset(dataset_repo, output_path, split='train', num_proc=4):
	import tiktoken
	from datasets import load_dataset

	enc = tiktoken.get_encoding('gpt2')
	ds = load_dataset(dataset_repo, split=split)

	def tokenize(example):
		ids = enc.encode_ordinary(example['text'])
		ids.append(enc.eot_token)
		return {'ids': ids, 'len': len(ids)}

	tokenized =  ds.map(tokenize, remove_columns=ds.column_names, num_proc=num_proc)

	total_tokens = sum(tokenized['len']) # for preallcation

	arr = np.memmap(output_path, dtype=np.uint16, mode='w+', shape=(total_tokens,))
	idx = 0
	for batch in tqdm(tokenized.iter(batch_size=1024), total=len(tokenized) // 1024, desc="Writing tokens"):
		for ids in batch['ids']:
			n = len(ids)
			arr[idx: idx + n] = ids
			idx += n

	arr.flush()
	print(f"Done. {idx:,} tokens saved to {output_path}")

class OpenWebTextDataset(Dataset):
	def __init__(self, ds_path, block_size):
		self.tokens = np.memmap(ds_path, dtype=np.uint16, mode='r')
		self.block_size = block_size

	def __len__(self):
		return (len(self.tokens) - 1) // self.block_size

	def __getitem__(self, idx):
		start = idx * self.block_size
		chunk = self.tokens[start : start + self.block_size + 1]
		x = torch.from_numpy(chunk[:-1].astype(np.int64))
		y = torch.from_numpy(chunk[1:].astype(np.int64))
		return x, y