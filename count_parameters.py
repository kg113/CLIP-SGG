"""
Count trainable parameters in the model
"""

import torch
from model import Net
from config import Base


def count_parameters(model):
    """
    Count total and trainable parameters in model
    
    Returns:
        total_params: Total number of parameters
        trainable_params: Number of trainable parameters
        frozen_params: Number of frozen parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return total_params, trainable_params, frozen_params


def count_parameters_by_module(model):
    """
    Count parameters for each module separately
    """
    module_params = {}
    
    for name, module in model.named_children():
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen = total - trainable
        
        module_params[name] = {
            'total': total,
            'trainable': trainable,
            'frozen': frozen
        }
    
    return module_params


def format_number(num):
    """Format large numbers with commas and M/B suffix"""
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B ({num:,})"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M ({num:,})"
    else:
        return f"{num:,}"


def main():
    config = Base()
    
    print("=" * 80)
    print("MODEL PARAMETER ANALYSIS")
    print("=" * 80)
    
    # Initialize model
    print("\nInitializing model...")
    model = Net(
        clip_model=config.clip_model,
        text_model=config.text_model,
        ep_len=config.ep_len,
        num_layers=config.num_layers,
        n_heads=config.n_heads,
        forward_expansion=config.forward_expansion,
        dropout=config.dropout,
        max_len=config.max_len,
        device='cpu'
    )
    
    # Overall statistics
    total, trainable, frozen = count_parameters(model)
    
    print("\n" + "-" * 80)
    print("OVERALL STATISTICS")
    print("-" * 80)
    print(f"\nTotal Parameters:      {format_number(total)}")
    print(f"Trainable Parameters:  {format_number(trainable)}")
    print(f"Frozen Parameters:     {format_number(frozen)}")
    print(f"\nTrainable Percentage:  {(trainable/total)*100:.2f}%")
    print(f"Frozen Percentage:     {(frozen/total)*100:.2f}%")
    
    # Module-level breakdown
    module_params = count_parameters_by_module(model)
    
    print("\n" + "-" * 80)
    print("MODULE-LEVEL BREAKDOWN")
    print("-" * 80)
    
    modules = {
        'ie': 'Image Encoder (CLIP Vision)',
        'mp': 'Mapping Network (Trainable)',
        'td': 'Text Decoder (GPT-2)'
    }
    
    for module_name, description in modules.items():
        if module_name in module_params:
            params = module_params[module_name]
            print(f"\n📦 {description}")
            print(f"   Total:     {format_number(params['total'])}")
            print(f"   Trainable: {format_number(params['trainable'])}")
            print(f"   Frozen:    {format_number(params['frozen'])}")
            print(f"   Trainable%: {(params['trainable']/params['total'])*100:.2f}%")
    
    # Detailed mapping network analysis
    print("\n" + "-" * 80)
    print("MAPPING NETWORK DETAILS (YOUR TRAINED COMPONENT)")
    print("-" * 80)
    
    mp_params = {}
    for name, param in model.mp.named_parameters():
        mp_params[name] = {
            'shape': tuple(param.shape),
            'params': param.numel(),
            'trainable': param.requires_grad
        }
    
    total_mp = 0
    for name, info in mp_params.items():
        status = "✓ Trainable" if info['trainable'] else "✗ Frozen"
        print(f"\n  {name}")
        print(f"    Shape: {info['shape']}")
        print(f"    Params: {format_number(info['params'])}")
        print(f"    Status: {status}")
        total_mp += info['params']
    
    print(f"\n  Total Mapping Network: {format_number(total_mp)}")
    
    # Architecture summary
    print("\n" + "-" * 80)
    print("ARCHITECTURE SUMMARY")
    print("-" * 80)
    print(f"\nModel Configuration:")
    print(f"  CLIP Model:       {config.clip_model}")
    print(f"  Text Model:       {config.text_model}")
    print(f"  Prefix Length:    {config.ep_len}")
    print(f"  Transformer Layers: {config.num_layers}")
    print(f"  Attention Heads:  {config.n_heads}")
    print(f"  Forward Expansion: {config.forward_expansion}")
    print(f"  Dropout:          {config.dropout}")
    print(f"  Max Length:       {config.max_len}")
    
    # What you actually train
    print("\n" + "-" * 80)
    print("⭐ WHAT YOU TRAIN")
    print("-" * 80)
    print(f"\nYou train {format_number(trainable)} parameters:")
    print(f"  1. Mapping Network (Transformer + Linear): {format_number(module_params['mp']['trainable'])}")
    print(f"  2. GPT-2 (partial - last few layers):     {format_number(module_params['td']['trainable'])}")
    print(f"\nFrozen (pre-trained, not trained by you):")
    print(f"  1. CLIP Vision Encoder:                   {format_number(module_params['ie']['frozen'])}")
    print(f"  2. GPT-2 (most layers):                   {format_number(module_params['td']['frozen'])}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
