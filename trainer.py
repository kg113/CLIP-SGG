'''
    Module contains Trainer used in training and testing processes.
'''

import io
import os

import matplotlib
matplotlib.rcParams['text.usetex'] = False  # Disable LaTeX rendering globally
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from tqdm import tqdm


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scaler,
        scheduler,
        train_loader,
        valid_loader,
        test_path='',
        ckp_path='',
        device='cpu',
        amp_dtype=None,
        log_interval=25,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_path = test_path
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

        # Initialize attributes with defaults
        self.cur_lr = self.optimizer.param_groups[0]['lr']
        self.epoch = 0
        self.train_loss = []
        self.valid_loss = []
        self.best_valid_loss = float('inf')
        self.test_result = None

        # load checkpoint (will override defaults if checkpoint exists)
        if ckp_path and os.path.isfile(ckp_path):
            self._load_ckp(
                ckp_path,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=True,
                train_loss=True,
                valid_loss=True,
                device=device
            )

    def train_epoch(self):
        self.model.train()
        self.epoch += 1
        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)
        running_loss = torch.zeros((), device=self.device)

        loop = tqdm(self.train_loader, total=num_batches, desc=f'Epoch: {self.epoch}')
        for batch_idx, (img_emb, cap, att_mask) in enumerate(loop):
            img_emb = img_emb.to(self.device, non_blocking=True)
            cap = cap.to(self.device, non_blocking=True)
            att_mask = att_mask.to(self.device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                loss = self.model.train_forward(img_emb=img_emb, trg_cap=cap, att_mask=att_mask)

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

        loop = tqdm(self.valid_loader, total=num_batches, desc='Validation')
        with torch.inference_mode():
            for batch_idx, (img_emb, cap, att_mask) in enumerate(loop):
                img_emb = img_emb.to(self.device, non_blocking=True)
                cap = cap.to(self.device, non_blocking=True)
                att_mask = att_mask.to(self.device, non_blocking=True)

                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                    loss = self.model.train_forward(img_emb=img_emb, trg_cap=cap, att_mask=att_mask)

                running_loss += loss.detach()
                if (batch_idx + 1) % self.log_interval == 0 or (batch_idx + 1) == num_batches:
                    loop.set_postfix(loss=f'{(running_loss / (batch_idx + 1)).item():.3f}')

        avg_loss = (running_loss / max(1, num_batches)).item()
        self.valid_loss.append(avg_loss)
        return avg_loss

    def _clean_caption(self, text):
        """
        Escapes matplotlib/LaTeX special characters and ensures trailing period for plotting.
        """
        from model import sanitize_caption
        text = sanitize_caption(text, escape_latex=True)
        if text and not text.endswith('.'):
            text += '.'
        return text

    def test_step(self, num_examples=8, batch_size=8):
        """Test on a small grid of images using batched inference and clean titles."""
        self.model.eval()

        if not os.path.exists(self.test_path):
            print(f"Warning: Test path not found: {self.test_path}. Skipping test step.")
            self.test_result = None
            return

        image_files = sorted([f for f in os.listdir(self.test_path) if f.endswith('.jpg')])
        num_examples = min(len(image_files), num_examples)

        if num_examples == 0:
            print(f"Warning: No images found in {self.test_path}. Skipping test step.")
            self.test_result = None
            return

        imgs = [
            Image.open(os.path.join(self.test_path, img_name)).convert('RGB')
            for img_name in image_files[:num_examples]
        ]

        captions = []
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
            for start in range(0, len(imgs), max(1, batch_size)):
                batch_imgs = imgs[start:start + max(1, batch_size)]
                results = self.model.generate_batch(batch_imgs)
                captions.extend(cap for cap, _ in results)

        ncols = 2
        nrows = (num_examples + ncols - 1) // ncols

        fig, axs = plt.subplots(nrows, ncols, figsize=(20, 6 * nrows))
        axs = np.atleast_2d(axs)

        for idx, (img, caption) in enumerate(zip(imgs, captions)):
            cleaned_caption = self._clean_caption(caption)
            row, col = idx // ncols, idx % ncols
            axs[row, col].imshow(img)
            axs[row, col].set_title(cleaned_caption, usetex=False, fontsize=10)
            axs[row, col].axis('off')

        for idx in range(num_examples, nrows * ncols):
            row, col = idx // ncols, idx % ncols
            axs[row, col].axis('off')

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        plt.close(fig)

        self.test_result = Image.open(io.BytesIO(buf.getvalue()))

    def get_training_data(self):
        return {
            'train_loss': self.train_loss,
            'valid_loss': self.valid_loss,
            'lr': self.cur_lr,
            'examples': self.test_result
        }

    def save_ckp(self, ckp_path):
        torch.save(
            {
                'epoch': self.epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'scaler_state_dict': self.scaler.state_dict(),
                'tloss': self.train_loss,
                'vloss': self.valid_loss,
                'best_valid_loss': self.best_valid_loss
            },
            ckp_path
        )

    def _load_ckp(
        self,
        checkpoint_fpath,
        optimizer=False,
        scheduler=False,
        scaler=False,
        epoch=False,
        train_loss=False,
        valid_loss=False,
        device='cpu'
    ):
        '''
            Loads entire checkpoint from file safely with weights_only=False.
        '''
        checkpoint = torch.load(checkpoint_fpath, map_location=device, weights_only=False)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if optimizer and 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except ValueError as e:
                    print(f"Warning: Could not restore optimizer state ({e}); starting optimizer fresh.")

            if scheduler and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if scaler and 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

            if epoch and 'tloss' in checkpoint:
                self.epoch = len(checkpoint['tloss'])

            if train_loss and 'tloss' in checkpoint:
                self.train_loss = checkpoint['tloss']

            if valid_loss and 'vloss' in checkpoint:
                self.valid_loss = checkpoint['vloss']
                if self.valid_loss:
                    self.best_valid_loss = float(min(self.valid_loss))

            if 'best_valid_loss' in checkpoint:
                self.best_valid_loss = float(checkpoint['best_valid_loss'])
        else:
            print("Warning: Checkpoint format not recognized. Loading only model weights.")
            if isinstance(checkpoint, dict):
                self.model.load_state_dict(checkpoint, strict=False)
            else:
                raise ValueError(f"Unexpected checkpoint format: {type(checkpoint)}")
