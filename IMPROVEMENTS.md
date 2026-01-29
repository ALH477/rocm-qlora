# ROCm QLoRA Nix Shell - Review & Improvements

## Key Issues Fixed

### 1. **bitsandbytes-rocm Package**
**Original:** `bitsandbytes-rocm`
**Issue:** This package doesn't exist in standard nixpkgs. The package is just `bitsandbytes`.
**Fix:** Changed to `bitsandbytes` (ROCm support detection is automatic in recent versions)

### 2. **Incomplete LD_LIBRARY_PATH**
**Original:** Only included rocblas, hipblas, and stdenv.cc.lib
**Issue:** Missing critical ROCm libraries needed for GPU compute
**Fix:** Added comprehensive library path including:
- rocm-runtime (HIP runtime)
- rocsparse (sparse operations)
- rocrand (random number generation)
- miopen (deep learning primitives)

### 3. **Missing Essential Packages**
Added packages commonly needed for QLoRA fine-tuning:
- `torchvision` - Often required even for NLP models
- `scipy` - Mathematical operations
- `tokenizers` - Fast tokenization
- `scikit-learn` - Metrics and evaluation
- `sentencepiece` - Required for LLaMA and similar models
- `protobuf` - Required by many HF models
- `rocm-smi` - AMD's equivalent to nvidia-smi

### 4. **Environment Variables**
Added important environment variables:
- `HSA_OVERRIDE_GFX_VERSION` - Override GPU architecture if needed
- `HIP_VISIBLE_DEVICES` - Control which GPUs are visible
- `PYTORCH_HIP_ALLOC_CONF` - Memory management optimizations
- `HF_HOME` and `TRANSFORMERS_CACHE` - Hugging Face cache management

### 5. **Platform-Specific Handling**
Added conditional inclusion of Linux-only packages to prevent errors on other platforms.

## Recent Improvements (v1.1.0)

### 6. **Enhanced Error Handling**
**Issue:** Generic error messages don't help with debugging ROCm issues
**Fix:** Implemented specific, actionable error messages:
- ROCm tools availability check with installation guidance
- ROCm runtime accessibility verification with driver troubleshooting
- PyTorch + ROCm integration testing with environment diagnostics
- Clear error messages pointing to specific solutions

### 7. **Dynamic Memory Management**
**Issue:** Static memory configuration doesn't adapt to different GPU VRAM
**Fix:** Implemented automatic VRAM-based optimization:
- Detects GPU VRAM using `rocm-smi`
- Sets appropriate `PYTORCH_HIP_ALLOC_CONF` based on VRAM size
- 16GB+ VRAM: `garbage_collection_threshold:0.8,max_split_size_mb:1024`
- <16GB VRAM: `garbage_collection_threshold:0.9,max_split_size_mb:512`

### 8. **Comprehensive Testing Suite**
**Issue:** Limited testing infrastructure with only basic rocm-test
**Fix:** Added comprehensive validation suite:
- `rocm-validation` app with 5 test categories
- ROCm tools availability verification
- ROCm runtime accessibility testing
- AMD GPU detection and enumeration
- PyTorch + ROCm integration validation
- GPU memory allocation and computation testing

### 9. **Reduced Configuration Duplication**
**Issue:** shell.nix duplicated flake.nix configuration unnecessarily
**Fix:** Simplified shell.nix to inherit from flake.nix:
- Eliminated redundant package definitions
- Ensured automatic synchronization between configurations
- Reduced maintenance overhead and potential inconsistencies

### 10. **Version Compatibility Checks**
**Issue:** No version constraints or compatibility verification
**Fix:** Added version compatibility infrastructure:
- NixOS 25.11 requirement warnings
- Version compatibility documentation
- Clear requirements for optimal ROCm support

### 11. **Improved Documentation**
**Issue:** Inconsistent examples and missing troubleshooting
**Fix:** Enhanced documentation with:
- Updated README.md with new features
- Version history tracking
- Enhanced troubleshooting section
- Comprehensive testing instructions
- Clear version compatibility matrix

## Usage Instructions

### 1. Enter the Shell
```bash
nix-shell shell.nix
```

### 2. Verify ROCm Setup
The shell automatically runs verification, but you can manually check:
```bash
# Check ROCm installation
rocminfo

# Check GPU status
rocm-smi

# Verify PyTorch can see ROCm
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. GPU Architecture Configuration
Find your GPU architecture:
```bash
rocminfo | grep "Name:"
```

Common architectures:
- **RX 6600/6700/6800/6900 XT**: gfx1030
- **RX 7600/7700/7800/7900 XT**: gfx1100
- **MI210/MI250**: gfx90a

If needed, set in the config or override:
```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0  # For gfx1030
```

### 4. Example QLoRA Fine-Tuning Script

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# Check ROCm availability
print(f"ROCm available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0)}")

# Model configuration
model_name = "meta-llama/Llama-2-7b-hf"  # Or your chosen model

# Load model in 4-bit
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.float16,
)

# Prepare for k-bit training
model = prepare_model_for_kbit_training(model)

# LoRA configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Load dataset (example)
dataset = load_dataset("your-dataset")

# Training arguments
training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    save_steps=100,
)

# Create trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    tokenizer=tokenizer,
)

# Start training
trainer.train()
```

## Common Issues & Solutions

### Issue: "ROCm not detected"
**Solution:** 
1. Verify ROCm installation: `rocminfo`
2. Check if GPU is visible: `rocm-smi`
3. Set HSA_OVERRIDE_GFX_VERSION if architecture mismatch

### Issue: "Out of memory"
**Solutions:**
1. Reduce batch size in TrainingArguments
2. Increase gradient_accumulation_steps
3. Use smaller model or LoRA rank
4. Adjust PYTORCH_HIP_ALLOC_CONF settings

### Issue: "bitsandbytes not working"
**Solution:**
ROCm support in bitsandbytes is relatively new. If issues persist:
1. Check nixpkgs version (newer is better)
2. Consider using GPTQ quantization instead
3. File an issue with your nixpkgs version

### Issue: "Module not found"
**Solution:**
Some models require additional dependencies:
```bash
# Inside nix-shell, install with pip if needed
pip install --user safetensors einops
```

## Performance Tips

1. **Memory Management**: The system now automatically adjusts `PYTORCH_HIP_ALLOC_CONF` based on your GPU VRAM
2. **Batch Size**: Start small (1-2) and increase gradually
3. **Gradient Checkpointing**: Enable if OOM issues persist
4. **Mixed Precision**: Always use `fp16=True` for faster training
5. **LoRA Rank**: Lower rank (8-16) = less memory, may need tuning
6. **GPU Target Optimization**: Set specific `rocmTargets` for your GPU model for optimal performance

## Monitoring During Training

```bash
# Terminal 1: Run training
python train.py

# Terminal 2: Monitor GPU
watch -n 1 rocm-smi

# Check memory usage
rocm-smi --showmeminfo vram
```

## Legal & IP Considerations for DSP Startup

As a founder handling legal aspects:

1. **Model Licenses**: Check base model license (LLaMA 2 has specific commercial terms)
2. **Dataset Rights**: Ensure you have rights to training data
3. **Fine-tuned Model IP**: Document your training process for IP protection
4. **Open Source Compliance**: Track all dependencies' licenses (transformers is Apache 2.0)
5. **Export Compliance**: Some models have export restrictions

## Next Steps

1. Test the shell: `nix-shell shell.nix`
2. Run comprehensive validation: `nix run .#rocm-validation`
3. Verify ROCm detection and GPU enumeration
4. Start with a small model/dataset to validate setup
5. Monitor GPU usage during training
6. Scale up once validated

## Validation Checklist

Before starting training, ensure all validation tests pass:
- [ ] ROCm tools available
- [ ] ROCm runtime accessible  
- [ ] AMD GPUs detected
- [ ] PyTorch + ROCm integration working
- [ ] GPU memory allocation and computation working

If any test fails, consult the troubleshooting section or run individual diagnostics.

## Additional Resources

- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [ROCm Documentation](https://rocm.docs.amd.com/)
- [NixOS ROCm Wiki](https://nixos.wiki/wiki/ROCm)
