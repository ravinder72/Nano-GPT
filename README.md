
# Nano_Chat_GPT

A simple character-level GPT training project using PyTorch.

This repo trains a small transformer on `input.txt` and generates text into `more.txt`.

## Project Files

- `gpt.py` - model definition, training loop, and generation code
- `input.txt` - training dataset
- `more.txt` - generated output (overwritten on each run)

## Model/Training Defaults

- Device: `cuda` if available, otherwise `cpu`
- Parameters: about `10.79M`
- `max_iters = 5000`
- `block_size = 256`
- `batch_size = 64`

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy
```

Install one PyTorch build depending on your target:

GPU (CUDA):

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

CPU:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run

```powershell
python gpt.py
```

After training, the script writes generated text to `more.txt` using write mode (`'w'`), so previous content is replaced.

## Save and Reuse Trained Model

Training now saves a checkpoint file (`gpt_checkpoint.pt`) automatically at the end.

Resume training from saved checkpoint:

```powershell
python gpt.py --resume
```

Generate text from saved checkpoint without retraining:

```powershell
python gpt.py --generate-only
```

Use a custom checkpoint/output path if needed:

```powershell
python gpt.py --checkpoint my_model.pt --output my_output.txt
```

## License

GNU General Public License v3.0. See `LICENSE`.
