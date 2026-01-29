# ROCm QLoRA Flake Module

**Copyright (c) 2025, DeMoD LLC**  
**License**: BSD-3-Clause  
**NixOS Version**: 25.11

This flake provides a complete ROCm-enabled QLoRA fine-tuning environment for AMD GPUs.

## Features

- **Development Shell**: Complete Python ML environment with ROCm support
- **NixOS Module**: System-wide installation option
- **Home Manager Module**: User-level installation option
- **Flake Apps**: Standalone testing utilities
- **BSD-3-Clause Licensed**: Clear IP protection for DeMoD LLC
- **Enhanced Validation**: Comprehensive ROCm environment testing
- **Dynamic Memory Management**: Automatic VRAM-based optimization
- **Improved Error Handling**: Specific, actionable error messages

## Quick Start

### As Development Shell

```bash
# Enter development environment
nix develop github:your-org/rocm-qlora-flake

# Or locally
nix develop

# Run ROCm test
nix run .#rocm-test
```

### As NixOS Module

Add to your `flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    rocm-qlora.url = "github:your-org/rocm-qlora-flake";
  };

  outputs = { self, nixpkgs, rocm-qlora, ... }: {
    nixosConfigurations.your-host = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        rocm-qlora.nixosModules.default
      ];
    };
  };
}
```

In your `configuration.nix`:

```nix
{
  programs.rocm-qlora = {
    enable = true;
    rocmTargets = [ "gfx1100" ];  # RX 7900 XTX
    huggingfaceCache = "/var/cache/huggingface";
  };
}
```

### As Home Manager Module

Add to your home-manager configuration:

```nix
{
  imports = [
    rocm-qlora.homeManagerModules.default
  ];

  programs.rocm-qlora = {
    enable = true;
    rocmTargets = [ "gfx1100" ];
    huggingfaceCache = "${config.home.homeDirectory}/.cache/huggingface";
  };
}
```

## GPU Target Configuration

Find your GPU architecture:

```bash
rocminfo | grep "Name:"
```

Common targets:
- **RX 6600/6700/6800/6900 XT**: `gfx1030`
- **RX 7600/7700/7800/7900 XT/XTX**: `gfx1100`
- **RX 7900 GRE**: `gfx1100`
- **MI210/MI250**: `gfx90a`

### GPU Target Configuration

Add to your `configuration.nix`:

```nix
{
  programs.rocm-qlora = {
    enable = true;
    rocmTargets = [ "gfx1100" ];  # Set your specific GPU target
    huggingfaceCache = "/var/cache/huggingface";
  };
}
```

**Note**: If not specified, the system will auto-detect and use all available GPU targets.

## Included Packages

### Core ML Stack
- PyTorch with ROCm support
- Transformers, Datasets, Accelerate
- PEFT (Parameter-Efficient Fine-Tuning)
- TRL (Transformer Reinforcement Learning)
- bitsandbytes (4-bit/8-bit quantization)

### Utilities
- ROCm tools: `rocminfo`, `rocm-smi`
- Development: Jupyter, IPython
- Data: pandas, matplotlib, scikit-learn

## Environment Variables

The flake automatically configures:

```bash
# ROCm libraries
LD_LIBRARY_PATH - ROCm runtime libraries

# ROCm control
HSA_OVERRIDE_GFX_VERSION - Override GPU architecture if needed
HIP_VISIBLE_DEVICES - Control visible GPUs (default: 0)

# PyTorch optimization
PYTORCH_HIP_ALLOC_CONF - Memory management settings

# Hugging Face
HF_HOME - Model cache directory
TRANSFORMERS_CACHE - Transformer models cache
```

## Usage Examples

### Basic QLoRA Training

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# Verify ROCm
print(f"ROCm available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load model in 4-bit
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.float16,
)

# Prepare for QLoRA
model = prepare_model_for_kbit_training(model)

# Configure LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Train...
```

### Monitor GPU Usage

```bash
# Watch GPU status
watch -n 1 rocm-smi

# Check memory
rocm-smi --showmeminfo vram

# Detailed info
rocminfo
```

## Testing

### Basic Testing

```bash
# Run basic ROCm test
nix run .#rocm-test

# Run comprehensive validation suite
nix run .#rocm-validation

# Manual verification
nix develop
python -c "import torch; print(torch.cuda.is_available())"
```

### Validation Suite

The enhanced validation suite (`rocm-validation`) performs:
- ✅ ROCm tools availability check
- ✅ ROCm runtime accessibility verification
- ✅ AMD GPU detection
- ✅ PyTorch + ROCm integration test
- ✅ GPU memory allocation and computation test

### Version Compatibility

**Required Versions:**
- **NixOS**: 25.11 (recommended for optimal ROCm support)
- **ROCm**: 5.7+ (auto-detected from system)
- **PyTorch**: Latest with ROCm support

**Compatibility Notes:**
- Older nixpkgs versions may have limited ROCm support
- GPU-specific optimizations require correct `rocmTargets` configuration
- Memory settings automatically adjust based on detected VRAM

## Troubleshooting

### ROCm Not Detected

1. Verify GPU: `rocminfo`
2. Check drivers: `rocm-smi`
3. Override architecture if needed:
   ```bash
   export HSA_OVERRIDE_GFX_VERSION=10.3.0  # For gfx1030
   ```

### Out of Memory

1. Reduce batch size
2. Increase gradient accumulation steps
3. Use smaller model or LoRA rank
4. Adjust memory config:
   ```bash
   export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256
   ```

### Package Issues

If bitsandbytes or other ROCm-specific packages fail:
- Ensure NixOS 25.11 is used (newest ROCm support)
- Check `nixpkgs.config.rocmSupport = true`
- Verify GPU target matches your hardware
- Run `nix run .#rocm-validation` for comprehensive diagnostics

## Legal Considerations for DSP Startup

As a founder handling legal/engineering:

1. **Model Licenses**: Verify base model terms (e.g., LLaMA 2 commercial use)
2. **Dataset Rights**: Ensure training data usage rights
3. **IP Documentation**: Document training processes for patent protection
4. **Open Source Compliance**: Track dependency licenses
5. **Export Control**: Some models have restrictions

## Contributing

This is proprietary software of DeMoD LLC under BSD-3-Clause license.

## Version History

### v1.1.0 - Enhanced Quality & Reliability
- **Improved Error Handling**: Specific, actionable error messages
- **Dynamic Memory Management**: Automatic VRAM-based optimization
- **Enhanced Testing**: Comprehensive validation suite with 5 test categories
- **Reduced Duplication**: Simplified shell.nix inherits from flake.nix
- **Better Documentation**: Updated examples and troubleshooting
- **Version Compatibility**: Added NixOS version requirements and checks

## License

BSD-3-Clause License - Copyright (c) 2025, DeMoD LLC. See `flake.nix` for full license text.

## Support

For issues related to:
- **Flake**: Contact DeMoD LLC
- **ROCm**: [ROCm Documentation](https://rocm.docs.amd.com/)
- **NixOS**: [NixOS Wiki](https://nixos.wiki/wiki/ROCm)
- **ML Libraries**: Respective project documentation
