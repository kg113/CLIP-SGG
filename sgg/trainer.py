"""Trainer for the SGG-enhanced captioning model."""

import os
import sys
import torch
from tqdm import tqdm

_SGG_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_SGG_DIR)
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

from sgg.dataset import move_graph_batch


class SGGTrainer:
    def __init__(
        self,
        model,
        optimizer,
        scaler,
        scheduler,
        train_loader,
        valid_loader,
        ckp_path: str = '',
        device='cpu',
        amp_dtype=None,
        log_interval: int = 25,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.ckp_path = ckp_path
        self.device = device
        self.log_interval = max(1, int(log_interval))

        is_cuda = torch.device(device).type == 'cuda'
        if amp_dtype == 'fp32' or not is_cuda:
            self.use_amp = False
            self.amp_dtype = None
        elif amp_dtype is not None:
            self.use_amp = True
            self.amp_dtype = amp_dtype
        else:
            self.use_amp = True
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.use_scaler = (
            self.scaler is not None
            and self.scaler.is_enabled()
            and self.amp_dtype == torch.float16
        )
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        self.cur_lr = self.optimizer.param_groups[0]['lr']
        self.epoch = 0
        self.train_loss = []
        self.valid_loss = []
        self.best_valid_loss = float('inf')

        if ckp_path and os.path.isfile(ckp_path):
            self._load_ckp(ckp_path, device=device)

    def train_epoch(self):
        self.model.train()
        self.epoch += 1
        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)
        running_loss = torch.zeros((), device=self.device)

        loop = tqdm(self.train_loader, total=num_batches, desc=f'SGG Epoch: {self.epoch}')
        for batch_idx, (img_emb, cap, att_mask, graph_batch) in enumerate(loop):
            img_emb = img_emb.to(self.device, non_blocking=True)
            cap = cap.to(self.device, non_blocking=True)
            att_mask = att_mask.to(self.device, non_blocking=True)
            graph_batch = move_graph_batch(graph_batch, self.device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                loss = self.model.train_forward(
                    img_emb=img_emb, trg_cap=cap, att_mask=att_mask, graph_batch=graph_batch
                )

            if self.use_scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=5.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=5.0)
                self.optimizer.step()

            self.optimizer.zero_grad(set_to_none=True)
            running_loss += loss.detach()

            if (batch_idx + 1) % self.log_interval == 0 or (batch_idx + 1) == num_batches:
                loop.set_postfix(loss=f'{(running_loss / (batch_idx + 1)).item():.3f}')

        avg_loss = (running_loss / max(1, num_batches)).item()
        self.cur_lr = self.optimizer.param_groups[0]['lr']
        self.train_loss.append(avg_loss)
        self.scheduler.step()
        return avg_loss

    def valid_epoch(self):
        self.model.eval()
        num_batches = len(self.valid_loader)
        running_loss = torch.zeros((), device=self.device)

        loop = tqdm(self.valid_loader, total=num_batches, desc='SGG Validation')
        with torch.inference_mode():
            for batch_idx, (img_emb, cap, att_mask, graph_batch) in enumerate(loop):
                img_emb = img_emb.to(self.device, non_blocking=True)
                cap = cap.to(self.device, non_blocking=True)
                att_mask = att_mask.to(self.device, non_blocking=True)
                graph_batch = move_graph_batch(graph_batch, self.device, non_blocking=True)

                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                    loss = self.model.train_forward(
                        img_emb=img_emb, trg_cap=cap, att_mask=att_mask, graph_batch=graph_batch
                    )

                running_loss += loss.detach()
                if (batch_idx + 1) % self.log_interval == 0 or (batch_idx + 1) == num_batches:
                    loop.set_postfix(loss=f'{(running_loss / (batch_idx + 1)).item():.3f}')

        avg_loss = (running_loss / max(1, num_batches)).item()
        self.valid_loss.append(avg_loss)
        return avg_loss

    def get_gate_norm(self) -> float:
        return float(self.model.graph_encoder.graph_gate.detach().tanh().abs().mean().item())

    def get_patch_gate_norm(self) -> float:
        if hasattr(self.model.graph_encoder, 'patch_gate'):
            return float(self.model.graph_encoder.patch_gate.detach().tanh().abs().mean().item())
        return 0.0

    def save_ckp(self, ckp_path: str):
        torch.save(
            {
                'epoch': self.epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'scaler_state_dict': self.scaler.state_dict(),
                'tloss': self.train_loss,
                'vloss': self.valid_loss,
                'best_valid_loss': self.best_valid_loss,
                'arch_config': getattr(self.model, 'arch_config', {}),
            },
            ckp_path,
        )

    def _load_ckp(self, checkpoint_fpath: str, device='cpu'):
        checkpoint = torch.load(checkpoint_fpath, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except ValueError as e:
                    print(f'Warning: Could not restore optimizer state ({e}); starting optimizer fresh.')
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'tloss' in checkpoint:
                self.train_loss = checkpoint['tloss']
                self.epoch = len(checkpoint['tloss'])
            if 'vloss' in checkpoint:
                self.valid_loss = checkpoint['vloss']
                if self.valid_loss:
                    self.best_valid_loss = float(min(self.valid_loss))
            if 'best_valid_loss' in checkpoint:
                self.best_valid_loss = float(checkpoint['best_valid_loss'])
        else:
            self.model.load_state_dict(checkpoint, strict=False)
