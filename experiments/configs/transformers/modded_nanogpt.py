"""Settings for experiments.transformers.modded_nanogpt. Edit CONFIG, then run the module.

None keeps an existing automatic/default-dependent setting where supported.
"""

CONFIG = {
    # Gnome only: build the basis from the main gradient; keep surrogate curvature.
    'use_soap_basis': True,
    # How GNOME moves the moments when the basis changes, independent of its source.
    'basis_transport': 'overlap',
    # Choices: 'benchmark', 'dev'.
    'preset': 'benchmark',
    # Choices: 'muon', 'gnome_hutchinson', 'gnome_fisher', 'soap', 'soap_h', 'adamw'.
    'optimizer': 'gnome_hutchinson',
    # Choices: 'auto', 'cuda', 'mps', 'cpu'.
    'device': 'auto',
    # Choices: 'auto', 'float32', 'bfloat16'.
    'dtype': 'auto',
    # Opt-in CUDA model compilation
    'compile': False,
    # 'soap_h' uses nonzero hidden projections and can be tested without Hyperball.
    'initialization': 'reference',
    # Hyperball on hidden matrices, Track 3 #27 AdamW on all other parameters.
    # Requires 'soap_h' initialization. Hidden LR decays with lr_pow.
    'hyperball': False,
    # Share one GNOME Hutchinson pass for hidden matrices and output weight.
    # Embeddings and scalars use AdamW. With hyperball=False, hidden LR starts at lr.
    'gnome_head': False,
    # Apply the hidden polynomial multiplier to the GNOME head's own starting LR.
    'head_uses_hidden_schedule': False,
    # On resume, start the shared polynomial decay at the checkpoint's GNOME rates.
    'anchor_gnome_lr': False,
    'hyperball_lr': 0.018,
    # Polynomial schedule duration for hidden matrices in either split setup.
    'hyperball_lr_steps': 3200,
    # Output weight initialization std (default: reference zero init); overrides only the output
    # head
    'head_init_std': 0.0,
    # Keep embedding weights/optimizer state in FP32 while retaining the chosen compute dtype
    'fp32_embedding': True,
    'seed': 0,
    # None uses the selected preset. Track 3 runs 3,250 steps with 12 layers,
    # width 768, six 128-wide heads and 512 sequences of 1,024 tokens per step.
    'steps': None,
    'vocab_size': None,
    'n_layer': None,
    'n_embd': None,
    'head_dim': None,
    'seq_len': None,
    'batch_tokens': None,
    'val_tokens': None,
    # Sequences per forward; global batch is unchanged
    'microbatch_size': 16,
    # Gnome samples five curvature sequences, or the full batch if smaller.
    'aux_batch_size': None,
    # Optional Hutchinson memory limits, in sequences and vocabulary columns.
    'aux_microbatch_size': None,
    'aux_vocab_chunk_size': None,
    # Gnome/SOAP/AdamW LR, or Muon hidden-matrix LR
    'lr': 2e-3,
    'weight_decay': None,
    'beta1': .90,
    'beta2': .99,
    'eps': 1e-12,
    'shampoo_beta': 0.99,
    # Optional linear GNOME ramp: (start, end) and final (beta1, beta2, shampoo_beta).
    'beta_ramp_steps': None,
    'beta_targets': None,
    # Normalize each GNOME tensor's curvature estimate before updating its EMA.
    'norm_free': False,
    'precondition_frequency': 5,
    'max_precond_dim': 4096,
    # Fixed Gnome radius when decay_steps is zero. Set to 0 to skip the damping solve.
    'trust_region': 1.0,
    # Positive decay_steps selects log-cosine decay from max to min instead.
    'trust_region_max': None,
    'trust_region_min': None,
    'trust_region_decay_steps': 0,
    # Gnome only: clamp each damped coordinate before rotating back.
    'coordinate_clip': True,
    'coordinate_clip_limit': 1.0,
    # 0 disables clipping (reference default)
    'max_grad_norm': 0,
    'muon_momentum': 0.95,
    # Muon / GNOME-H auxiliary AdamW embedding LR (default: 0.7)
    'embed_lr': None,
    # Output weight, either AdamW or ordinary Gnome in the hybrid preset.
    'head_lr': 0.004,
    # Auxiliary AdamW only
    'scalar_lr': 0.015,
    # Auxiliary AdamW only
    'aux_weight_decay': 0.001,
    # Split optimizers can run the auxiliary LR schedule beyond the last update.
    # None uses the training step count.
    'aux_lr_steps': None,
    'warmup_steps': 0,
    # Linear warmup, then reference linear cooldown or immediate cosine decay Choices: 'linear',
    # 'cosine', 'polynomial'.
    'lr_schedule': 'polynomial',
    # Power for polynomial decay.
    'lr_pow': 1.2,
    # Cosine schedule's final LR as a fraction of each group's initial LR
    'min_lr_frac': 0.1,
    # Final fraction with linear LR decay; ignored for lr_schedule cosine
    'cooldown_frac': 0.7,
    # Default: 125, then 25 during the final 10%
    'val_every': None,
    'log_every': 10,
    'data_dir': 'experiments/data/fineweb10B',
    # None fetches missing shards for this run, 0 is offline, N prefetches at least N.
    # Each shard is about 200 MB. Set download_only to populate the cache and exit.
    'download_shards': None,
    'download_only': False,
    # Offline development check, requires preset dev
    'synthetic': False,
    'runs_dir': 'runs',
    # Replace this run's checkpoint after each successful validation.
    'save_checkpoint': False,
    # A validation .pt file starts a new run at the next update.
    'resume_from': None,
    'quiet': False,
}
