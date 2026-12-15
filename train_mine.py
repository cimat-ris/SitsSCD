import os

from tqdm import tqdm
from models.module import SitsScdModel
from os.path import isfile, join
from shutil import copyfile
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor
from lightning_fabric.utilities.rank_zero import _get_rank
import wandb
import torch

# Registering the "eval" resolver allows for advanced config
# interpolation with arithmetic operations in hydra:
# https://omegaconf.readthedocs.io/en/2.3_branch/how_to_guides.html
OmegaConf.register_new_resolver("eval", eval)

def wandb_init(cfg):
    directory = cfg.checkpoints.dirpath
    if isfile(join(directory, "wandb_id.txt")):
        with open(join(directory, "wandb_id.txt"), "r") as f:
            wandb_id = f.readline()
    else:
        rank = _get_rank()

        #from wandl.util import generate_id
        from wandb.sdk.lib.runid import generate_id
        wandb_id = generate_id()

        print(f"Generated wandb id: {wandb_id}")
        if rank == 0 or rank is None:
            with open(join(directory, "wandb_id.txt"), "w") as f:
                f.write(str(wandb_id))

    return wandb_id

def load_model(cfg, dict_config, wandb_id, callbacks):
    directory = cfg.checkpoints.dirpath
    if isfile(join(directory, "last.ckpt")):
        checkpoint_path = join(directory, "last.ckpt")
        model = SitsScdModel.load_from_checkpoint(checkpoint_path, cfg=cfg.model)
        ckpt_path = join(directory, "last.ckpt")
        print(f"Loading form checkpoint ... {ckpt_path}")
    else:
        ckpt_path = None
        log_dict = {"model": dict_config["model"], "dataset": dict_config["dataset"]}
        model = SitsScdModel(cfg.model)

    trainer, strategy = cfg.trainer, cfg.trainer.strategy
    trainer = instantiate(
        trainer, strategy=strategy, logger=None, callbacks=callbacks,
    )
    return trainer, model, ckpt_path


def project_init(cfg):
    print("Working directory set to {}".format(os.getcwd()))
    directory = cfg.checkpoints.dirpath
    os.makedirs(directory, exist_ok=True)


def callback_init(cfg):
    monitor = cfg.checkpoints["monitor"]
    filename = cfg.checkpoints["filename"]
    cfg.checkpoints["monitor"] = monitor + "_out"
    cfg.checkpoints["filename"] = filename + "_out"
    checkpoint_callback_out = instantiate(cfg.checkpoints)
    cfg.checkpoints["monitor"] = monitor + "_in"
    cfg.checkpoints["filename"] = filename + "_in"
    checkpoint_callback_in = instantiate(cfg.checkpoints)
    progress_bar = instantiate(cfg.progress_bar)
    lr_monitor = LearningRateMonitor()
    callbacks = [checkpoint_callback_out, checkpoint_callback_in, progress_bar, lr_monitor]
    return callbacks


def init_datamodule(cfg):
    datamodule = instantiate(cfg.datamodule)
    datamodule.prepare_data()  # Downloads/processes data if defined
    datamodule.setup(stage="fit")  # Instantiates self.train_dataset and self.val_dataset
    return datamodule

def main():
    cfg = OmegaConf.load("configs/myconfig.yaml")
    dict_config = OmegaConf.to_container(cfg, resolve=True)
    callbacks = callback_init(cfg)
    datamodule = init_datamodule(cfg)
    project_init(cfg)
    wandb_id = wandb_init(cfg)

    logger = instantiate(cfg.logger, id=wandb_id, resume="allow")
    log_dict = {"model": dict_config["model"], "dataset": dict_config["dataset"]}
    logger._wandb_init.update({"config": log_dict})
    
    best_val_loss = float('inf')  # Initialize best validation loss
    model = SitsScdModel(cfg.model)

    trainer, strategy = cfg.trainer, cfg.trainer.strategy
    callbacks = callback_init(cfg)
    trainer = instantiate(
        trainer, strategy=strategy, logger=None, callbacks=callbacks,
    )
    model.datamodule = datamodule
    #trainer.fit(model, datamodule=datamodule, ckpt_path=None)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.model.optimizer.optim.lr)

    best_val_loss = float('inf')  # Initialize best validation loss

    model.to("cuda")  # Move model to GPU

    # My own version without lightning
    for epoch in range(cfg.trainer.max_epochs):
        model.train()
        # Progress bar for training loop
        for batch in tqdm(datamodule.train_dataloader(), desc=f"Training Epoch {epoch}"):
            # Move all elements of the batch dictionary to GPU, if they are tensors
            batch = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            batch["data"] = batch["data"].float()  # Ensure data is float32
            loss = model.training_step(batch, batch_idx=0)
            # Here you would typically perform backpropagation and optimizer steps
            # Perform backpropagation and optimizer steps
            print(loss['focal'])

            loss['focal'].backward()
            optimizer.step()
            optimizer.zero_grad()
            model.zero_grad()
            loss['focal'].detach()
            loss['loss'].detach()
        print(f"Epoch {epoch}, Training Loss: {loss['focal']}")
        # Validation loop
        model.eval()
        with torch.no_grad():
            for batch in datamodule.val_dataloader():
                val_loss = model.validation_step(batch, batch_idx=0)
                print(f"Epoch {epoch}, Validation Loss: {val_loss.item()}")

        # If val_loss is better than previous best, save the model checkpoint
        # You can implement your own logic to track the best validation loss and save the model accordingly
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), join(cfg.checkpoints.dirpath, "best_model.pth"))
            print(f"Saved best model at epoch {epoch} with validation loss {best_val_loss.item()}")

if __name__ == "__main__":
    main()
