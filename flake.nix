# flake.nix
# ROCm QLoRA Fine-Tuning Development Environment
# Copyright (c) 2025, DeMoD LLC
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

{
  description = "ROCm QLoRA Fine-Tuning Development Environment for AMD GPUs";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            rocmSupport = true;
            allowUnfree = true;
            # GPU targets are now configurable via module options
            # rocmTargets will be set by the module configuration
          };
        };

        # Python environment with ML packages
        pythonEnv = pkgs.python3.withPackages (ps: with ps; [
          # Core ML Frameworks
          torch
          torchvision
          numpy
          scipy

          # Hugging Face Stack
          transformers
          datasets
          accelerate
          peft
          trl
          tokenizers

          # Quantization
          bitsandbytes

          # Evaluation
          scikit-learn

          # Utilities
          tqdm
          pandas
          matplotlib
          sentencepiece
          protobuf

          # Development
          ipython
          jupyter
        ] ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
          gpustat
        ]);

        # ROCm library path - use Nix's built-in library management
        rocmLibPath = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib
          pkgs.rocmPackages.rocm-runtime
          pkgs.rocmPackages.rocblas
          pkgs.rocmPackages.hipblas
          pkgs.rocmPackages.rocsparse
          pkgs.rocmPackages.rocrand
          pkgs.rocmPackages.miopen
          pkgs.rocmPackages.rocm-comgr
          pkgs.rocmPackages.clr
        ];

      in
      {
        # Development shell with improved error handling
        devShells.default = pkgs.mkShell {
          name = "rocm-qlora-env";

          packages = [
            pythonEnv
            pkgs.git
            pkgs.vim
            pkgs.htop
          ] ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
            pkgs.rocminfo
            pkgs.rocmPackages.rocm-smi
          ];

          shellHook = ''
            # Version compatibility check
            if ! command -v nixos-version &> /dev/null; then
              echo "WARNING: This flake requires NixOS 25.11 for optimal ROCm support"
            fi

            # ROCm library paths
            export LD_LIBRARY_PATH="${rocmLibPath}:$LD_LIBRARY_PATH"

            # ROCm environment variables
            export HSA_OVERRIDE_GFX_VERSION=''${HSA_OVERRIDE_GFX_VERSION:-}
            export HIP_VISIBLE_DEVICES=''${HIP_VISIBLE_DEVICES:-0}

            # Dynamic memory configuration based on GPU VRAM
            if command -v rocm-smi &> /dev/null; then
              VRAM_GB=$(rocm-smi --showmeminfo vram 2>/dev/null | grep "Total Memory" | awk '{print $4}' | head -1)
              if [ -n "$VRAM_GB" ] && [ "$VRAM_GB" -gt 16 ] 2>/dev/null; then
                export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:1024
              else
                export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:512
              fi
            else
              export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:512
            fi

            # Hugging Face cache with configurable path
            export HF_HOME="''${HF_HOME:-$HOME/.cache/huggingface}"
            export TRANSFORMERS_CACHE="$HF_HOME/transformers"

            # Python path
            export PYTHONPATH="$PWD:$PYTHONPATH"

            # Welcome message with better error handling
            echo "══════════════════════════════════════════════════════════════════"
            echo "  DeMoD LLC - ROCm QLoRA Fine-Tuning Environment"
            echo "  NixOS 25.11 | BSD-3-Clause License"
            echo "══════════════════════════════════════════════════════════════════"
            echo ""
            echo "Available commands:"
            echo "  rocminfo          - Check ROCm installation details"
            echo "  rocm-smi          - Monitor AMD GPU usage"
            echo "  python            - Python with ML packages"
            echo ""
            echo "Verifying ROCm availability..."
            
            # Improved ROCm verification with specific error messages
            if ! command -v rocminfo &> /dev/null; then
              echo "ERROR: ROCm tools not found. Please ensure ROCm is properly installed."
              echo "See: https://rocm.docs.amd.com/"
            else
              echo "ROCm tools: ✓ Available"
              if ! rocminfo &> /dev/null; then
                echo "ERROR: ROCm runtime not accessible. Check drivers and permissions."
              else
                echo "ROCm runtime: ✓ Accessible"
              fi
            fi
            
            # Test PyTorch + ROCm integration
            python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'ROCm available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'  Memory: {props.total_memory / 1e9:.2f} GB')
        print(f'  Compute capability: {props.major}.{props.minor}')
else:
    print('ERROR: PyTorch cannot access ROCm. Check installation and environment.')
            " 2>/dev/null || echo "ERROR: PyTorch verification failed. Check Python environment."
            
            echo ""
            echo "══════════════════════════════════════════════════════════════════"
          '';
        };

        # Export packages for use as a module
        packages = {
          default = pythonEnv;
          pythonEnv = pythonEnv;
        };

        # Apps for easy execution with enhanced testing
        apps = {
          rocm-test = {
            type = "app";
            program = "${pkgs.writeShellScript "rocm-test" ''
              export LD_LIBRARY_PATH="${rocmLibPath}:$LD_LIBRARY_PATH"
              ${pythonEnv}/bin/python -c "
import torch
print('='*70)
print('ROCm Environment Test')
print('='*70)
print(f'PyTorch version: {torch.__version__}')
print(f'ROCm available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'  Memory: {props.total_memory / 1e9:.2f} GB')
        print(f'  Compute capability: {props.major}.{props.minor}')
        print(f'  Multi-processor count: {props.multi_processor_count}')
else:
    print('ROCm not detected!')
print('='*70)
              "
            ''}";
          };
          
          rocm-validation = {
            type = "app";
            program = "${pkgs.writeShellScript "rocm-validation" ''
              set -e
              echo "ROCm Validation Suite"
              echo "====================="
              
              # Check ROCm installation
              if ! command -v rocminfo &> /dev/null; then
                echo "FAIL: ROCm tools not installed"
                exit 1
              fi
              echo "✓ ROCm tools available"
              
              # Check ROCm runtime
              if ! rocminfo &> /dev/null; then
                echo "FAIL: ROCm runtime not accessible"
                exit 1
              fi
              echo "✓ ROCm runtime accessible"
              
              # Check GPU detection
              GPU_COUNT=$(rocminfo | grep -c "Name:")
              if [ "$GPU_COUNT" -eq 0 ]; then
                echo "FAIL: No AMD GPUs detected"
                exit 1
              fi
              echo "✓ Detected $GPU_COUNT AMD GPU(s)"
              
              # Check PyTorch + ROCm
              export LD_LIBRARY_PATH="${rocmLibPath}:$LD_LIBRARY_PATH"
              if ! ${pythonEnv}/bin/python -c "import torch; assert torch.cuda.is_available(), 'ROCm not available in PyTorch'" 2>/dev/null; then
                echo "FAIL: PyTorch cannot access ROCm"
                exit 1
              fi
              echo "✓ PyTorch + ROCm integration working"
              
              # Check memory allocation
              if ! ${pythonEnv}/bin/python -c "
import torch
x = torch.randn(100, 100).cuda()
y = torch.randn(100, 100).cuda()
z = torch.mm(x, y)
assert z.is_cuda, 'Matrix multiplication failed on GPU'
print('✓ GPU memory allocation and computation working')
              " 2>/dev/null; then
                echo "FAIL: GPU computation test failed"
                exit 1
              fi
              
              echo ""
              echo "All tests passed! ROCm environment is ready for QLoRA training."
            ''}";
          };
        };
      }
    ) // {
      # Flake module for NixOS/home-manager integration
      nixosModules.default = { config, lib, pkgs, ... }:
        with lib;
        let
          cfg = config.programs.rocm-qlora;
        in
        {
          options.programs.rocm-qlora = {
            enable = mkEnableOption "ROCm QLoRA development environment";
            
            rocmTargets = mkOption {
              type = types.listOf types.str;
              default = [];
              example = [ "gfx1100" ];
              description = "Specific ROCm GPU targets (e.g., gfx1100 for RX 7000 series)";
            };
            
            huggingfaceCache = mkOption {
              type = types.str;
              default = "$HOME/.cache/huggingface";
              description = "Directory for Hugging Face model cache";
            };
          };

          config = mkIf cfg.enable {
            nixpkgs.config = {
              rocmSupport = true;
              allowUnfree = true;
            } // (if cfg.rocmTargets != [] then {
              rocmTargets = cfg.rocmTargets;
            } else {});

            environment.systemPackages = with pkgs; [
              (python3.withPackages (ps: with ps; [
                torch
                torchvision
                numpy
                scipy
                transformers
                datasets
                accelerate
                peft
                trl
                tokenizers
                bitsandbytes
                scikit-learn
                tqdm
                pandas
                matplotlib
                sentencepiece
                protobuf
                ipython
                jupyter
              ]))
              git
              vim
              htop
              rocminfo
              rocmPackages.rocm-smi
            ];

            environment.variables = {
              HF_HOME = cfg.huggingfaceCache;
              TRANSFORMERS_CACHE = "${cfg.huggingfaceCache}/transformers";
            };

            # Add systemd environment for ROCm
            environment.sessionVariables = {
              PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.9,max_split_size_mb:512";
            };
          };
        };

      # Home manager module
      homeManagerModules.default = { config, lib, pkgs, ... }:
        with lib;
        let
          cfg = config.programs.rocm-qlora;
        in
        {
          options.programs.rocm-qlora = {
            enable = mkEnableOption "ROCm QLoRA development environment";
            
            rocmTargets = mkOption {
              type = types.listOf types.str;
              default = [];
              example = [ "gfx1100" ];
              description = "Specific ROCm GPU targets";
            };
            
            huggingfaceCache = mkOption {
              type = types.str;
              default = "${config.home.homeDirectory}/.cache/huggingface";
              description = "Directory for Hugging Face model cache";
            };
          };

          config = mkIf cfg.enable {
            home.packages = with pkgs; [
              (python3.withPackages (ps: with ps; [
                torch
                torchvision
                numpy
                scipy
                transformers
                datasets
                accelerate
                peft
                trl
                tokenizers
                bitsandbytes
                scikit-learn
                tqdm
                pandas
                matplotlib
                sentencepiece
                protobuf
                ipython
                jupyter
              ]))
              git
              rocminfo
              rocmPackages.rocm-smi
            ];

            home.sessionVariables = {
              HF_HOME = cfg.huggingfaceCache;
              TRANSFORMERS_CACHE = "${cfg.huggingfaceCache}/transformers";
              PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.9,max_split_size_mb:512";
            };
          };
        };
    };
}
