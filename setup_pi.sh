#!/bin/bash
# One-time setup on a Raspberry Pi 4/5 (64-bit Raspberry Pi OS) or any ARM64 Linux / emulator.
set -e
sudo apt-get update && sudo apt-get install -y python3-venv python3-dev build-essential cmake wget
python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt        # llama-cpp-python compiles here: 10-20 min on a Pi 4
[ -f model.gguf ] || wget -O model.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
python3 gen_history.py                                              # builds 6 weeks of vehicle history (a few minutes)
echo
echo "Setup done. Run the demo inside the 2-core, 2 GB limit with:"
echo "  ./run_demo.sh"
