# LLM Fine-Tuning and Preference Alignment (SFT → DPO)

My part of a team NLP course assignment: supervised fine-tuning of a small instruction model with QLoRA, followed by preference alignment with Direct Preference Optimization (DPO). Built with Hugging Face Transformers, PEFT and TRL on Kaggle GPUs.

## Pipeline

| Stage | Notebook | Model | Data | Method |
|---|---|---|---|---|
| Supervised fine-tuning | `Part2.ipynb` | Qwen2-1.5B-Instruct | 3,000 samples of flytech/python-codes-25k in chat format | 4-bit QLoRA (PEFT) |
| Preference alignment | `Part3-1.ipynb` | Qwen2-1.5B-Instruct + SFT adapter | jondurbin/truthy-dpo-v0.1 | DPO, β = 0.1, LoRA r = 16 |
| β comparison | `Part3-2.ipynb` | Qwen2-1.5B-Instruct + SFT adapter | jondurbin/truthy-dpo-v0.1 | DPO, β = 0.8 and 1.0 |

Each DPO run trains for 3 epochs, with reward accuracy and losses tracked in Weights & Biases.

## Credits

This was a team assignment. I implemented the QLoRA supervised fine-tuning and the DPO alignment stages in this repository.

## Stack

Python, PyTorch, Hugging Face Transformers, PEFT, TRL, bitsandbytes, Weights & Biases, Kaggle.
