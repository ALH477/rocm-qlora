# shell.nix - Simplified development shell for ROCm QLoRA
# This file provides a lightweight entry point that inherits from flake.nix
# to avoid configuration duplication and ensure consistency.

{ pkgs ? import <nixpkgs> {
    config = {
        # Enable ROCm support for this shell
        rocmSupport = true;
        allowUnfree = true;
        # GPU targets will be configured via flake.nix or environment
    };
} }:

# Use the flake's development shell for consistency
# This ensures shell.nix and flake.nix stay in sync automatically
let
  # Import the flake to get the development shell
  flake = import ./flake.nix { inherit pkgs; };
in
flake.devShells.default
