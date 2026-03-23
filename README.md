# FYP

This is the repository for a final year project that does style transfer on videos.

# Installation

1) Create a venv
2) pip install -r requirements.txt

# Usage

## GPU Usage

The original environment uses a GPU with tensorflow, requiring a WSL environment to run.
The project is capable of running on a CPU.

## Command use

In the working directory of main.py:

python main.py --cimage (path to content video) --simage (path to style image) –temporal

-temporal flag enables the use of the temporal loss, removing the flag in the command skips over the loss.