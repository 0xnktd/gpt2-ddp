import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.nn.functional as F

from data import OpenWebTextDataset
from config import DatasetConfig, GPT2Config
from model import GPT2

NUM_EPOCHS = 10
LEARNING_RATE = 6e-4
WEIGHT_DECAY = 0.1

def setup(rank, world_size):
	os.environ['MASTER_ADDR'] = 'localhost'
	os.environ['MASTER_PORT'] = '12355'
	dist.init_process_group('nccl', rank=rank, world_size=world_size)
	torch.cuda.set_device(rank)

def cleanup():
	dist.destroy_process_group()

def train(rank, world_size):
	setup(rank, world_size)

	model_config = GPT2Config()
	dataset_config = DatasetConfig()

	if rank == 0:
		import wandb
		wandb.init(project="gpt2-ddp", config={
			"n_embed": model_config.n_embed,
			"n_layer": model_config.n_layer,
			"n_head": model_config.n_head,
			"batch_size": dataset_config.batch_size,
			"lr": LEARNING_RATE,
			"weight_decay": WEIGHT_DECAY,
			"world_size": world_size,
		})

	model = GPT2(
			model_config.vocab_size,
			model_config.n_embed,
			model_config.n_head,
			model_config.n_layer,
			model_config.block_size).to(rank)

	model = DDP(model, device_ids=[rank,])
	dataset = OpenWebTextDataset(f"/data/{dataset_config.bin_path}", model_config.block_size)
	sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
	dataloader = DataLoader(
					dataset,
					batch_size=dataset_config.batch_size,
					sampler=sampler)

	# GPT2 convention to use decay for 2D (linear weights, embeddings) but
	# not 1D params (biases, LayerNorm, gamma/beta)
	decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
	no_decay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
	optimizer = torch.optim.AdamW([
			{'params': decay_params, 'weight_decay': WEIGHT_DECAY},
			{'params': no_decay_params, 'weight_decay': 0.0}
		], lr=LEARNING_RATE, betas=(0.9, 0.95))

	for epoch in range(NUM_EPOCHS):
		sampler.set_epoch(epoch)

		for step, (x, y) in enumerate(dataloader):
			x, y = x.to(rank), y.to(rank)

			with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
				logits = model(x)
				loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			optimizer.step()
			optimizer.zero_grad(set_to_none=True)

			if rank == 0 and step % 100 == 0:
				global_step = step + epoch * len(dataloader)
				print(f"Epoch {epoch} | step {step} | loss {loss.item():.4f}")
				wandb.log({
					"loss": loss.item(),
					"epoch": epoch,
					"first_token": x[0][0].item(),
					"lr": optimizer.param_groups[0]["lr"],
				}, step=global_step)

		if rank == 0:
			os.makedirs('/data/checkpoints/', exists_ok=True)
			torch.save(model.module.state_dict(), f"/data/checkpoints/ckpt_epoch_{epoch}.pt")

	if rank == 0:
		wandb.finish()

	cleanup()

if __name__ == '__main__':
	import torch.multiprocessing as mp
	world_size = torch.cuda.device_count()
	mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)