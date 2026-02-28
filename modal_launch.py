import modal

image = (
	modal.Image.debian_slim(python_version='3.13')
	.uv_pip_install(
		"torch",
		"numpy",
		"datasets",
		"tiktoken",
		"wandb"
	)
	.add_local_dir('.', remote_path='/root', ignore=['.venv', '__pycache__'])
)

volume = modal.Volume.from_name('gpt2-data', create_if_missing=True)

app = modal.App('gpt-dataset-prep')

@app.function(
	image=image,
	volumes={'/data': volume},
	timeout = 60 * 60 * 2,
	cpu=4
)
def preprocess():
	from config import DatasetConfig
	from data import preprocess_dataset

	config = DatasetConfig()
	preprocess_dataset(config.dataset_repo, f"/data/{config.bin_path}")

	volume.commit()

@app.function(
	image=image,
	volumes={'/data': volume},
	gpu="A100:4",
	timeout=60*60*10,
	secrets=[modal.Secret.from_name("wandb")]
)
def run_training():
	import torch
	import torch.multiprocessing as mp
	from train import train

	world_size = torch.cuda.device_count()
	mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)


@app.local_entrypoint()
def main():
	run_training.remote()