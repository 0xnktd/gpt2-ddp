from dataclasses import dataclass, asdict

@dataclass
class GPT2Config:
	vocab_size: int = 50257
	block_size: int = 1024
	n_embed: int = 768
	n_head: int = 12
	n_layer: int = 12

@dataclass
class DatasetConfig:
	dataset_repo: str = "Geralt-Targaryen/openwebtext2"
	bin_path: str = "train.bin"
	batch_size: int = 16

if __name__ == '__main__':
	config = GPT2Config()
	print(asdict(config))