# 🎓 Growthwave Mentor-GPT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oreste-abizera/growthwave-mentor-gpt/blob/main/fine-tuning-pipeline-trained.ipynb)
[![Demo Video](https://img.shields.io/badge/Demo-YouTube-red?logo=youtube)](https://youtu.be/TcN75pUjGl8)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Gradio-orange?logo=gradio)](https://fc0b04d04f37b9124a.gradio.live)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/orabizera/Growthwave_Mentor_GPT)

**Growthwave Mentor-GPT** is a domain-specific Large Language Model fine-tuned to serve as a specialized coding mentor for students at Growthwave Academy. Built on top of Google's `Gemma-2b-it`, the model is adapted using parameter-efficient fine-tuning (QLoRA / LoRA) to provide clear, student-friendly explanations of programming concepts, debugging help, and algorithm guidance.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Fine-Tuning Methodology](#fine-tuning-methodology)
- [Performance Metrics](#performance-metrics)
- [How to Run](#how-to-run)
- [Demo](#demo)
- [Example Conversations](#example-conversations)
- [Project Structure](#project-structure)

---

## Project Overview

| Field | Detail |
|-------|--------|
| **Domain** | Education — Coding Mentorship |
| **Base Model** | `google/gemma-2b-it` (via `unsloth/gemma-2b-it-bnb-4bit`) |
| **Dataset** | `sahil2801/CodeAlpaca-20k` (20,022 examples) |
| **Fine-Tuning Method** | QLoRA (4-bit quantization + LoRA rank-16 adapters) |
| **Training Infrastructure** | NVIDIA Tesla T4 GPU (14.563 GB VRAM) via Modal.com |
| **Frameworks** | Unsloth 2026.2.1, PEFT, TRL SFTTrainer, Bitsandbytes |
| **Deployment** | Gradio ChatInterface (public share link) |
| **Author** | Oreste Abizera — African Leadership University, Feb 2026 |

---

## Dataset

**Source**: [`sahil2801/CodeAlpaca-20k`](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) from Hugging Face Datasets Hub.

| Statistic | Value |
|-----------|-------|
| Total examples | 20,022 |
| Features | `instruction`, `input`, `output` |
| Training split | 18,019 (90%) |
| Validation split | 2,003 (10%) |
| Topics covered | Arrays, sorting, string manipulation, algorithms, OOP, debugging, data structures, recursion |

### Preprocessing Steps

1. **Train/Validation Split**: Random 90/10 split with `seed=42` for reproducibility.
2. **Prompt Formatting**: Each example is formatted using the Gemma instruction-tuning chat template with a custom system persona:
   ```
   <start_of_turn>user
   You are an expert Coding Mentor for Growthwave Academy. Your goal is to
   explain logic clearly, provide clean code, and help students master the
   engineering lifecycle. If a question is not about coding or software
   engineering, politely redirect the learner back to coding topics.

   Instruction: {instruction}
   Input: {input}<end_of_turn>
   <start_of_turn>model
   {output}<end_of_turn>
   ```
3. **System Persona Injection**: A domain-specific mentor persona is embedded into every prompt to condition the model's behaviour and register the Growthwave context.
4. **Sequence Truncation**: All sequences are capped at **2048 tokens** to fit within the T4 GPU's 14.563 GB memory budget.
5. **Tokenization**: Uses Gemma's built-in SentencePiece tokenizer (via `unsloth`) with the model's native special tokens (`<start_of_turn>`, `<end_of_turn>`). Tokenization is applied lazily during SFTTrainer's data collation.

---

## Fine-Tuning Methodology

### Model & PEFT Configuration

| Parameter | Value |
|-----------|-------|
| Base model | `unsloth/gemma-2b-it-bnb-4bit` |
| Quantization | 4-bit (QLoRA) via `bitsandbytes` |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0 (optimized for Gemma) |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 3,686,400 (0.24% of 1.52B total) |
| Gradient checkpointing | `unsloth` (memory efficient) |
| Max sequence length | 2,048 tokens |

### Hyperparameter Experiments

| Experiment | LR | Batch Size | Grad Accum | Steps | LoRA Rank | Status | Notes |
|------------|----|------------|------------|-------|-----------|--------|-------|
| **Run 1** | 2e-4 | 2 | 4 (eff. 8) | 60 | 16 | ✅ Executed | Baseline run on T4, training time 556.64s |
| Run 2 | 5e-5 | 2 | 4 (eff. 8) | 100 | 16 | ⏭ Skipped | Lower LR for stability — skipped due to GPU quota |
| Run 3 | 2e-4 | 2 | 4 (eff. 8) | 100 | 8 | ⏭ Skipped | Reduced rank for efficiency — skipped due to GPU quota |

> **Note on Runs 2 & 3**: Due to GPU quota constraints on the free Modal.com tier, only Run 1 was fully executed. Run 2 (lower LR 5e-5) would be expected to converge more stably with slightly lower final loss. Run 3 (rank 8) would halve the adapter parameter count with negligible quality trade-off at this scale.

### Training Details (Run 1 — Confirmed Results)

| Parameter | Value |
|-----------|-------|
| Optimizer | `adamw_8bit` |
| LR Scheduler | Linear with 5 warmup steps |
| Weight decay | 0.01 |
| Precision | FP16 |
| Training start | 2026-02-22 16:07:21 UTC |
| Training end | 2026-02-22 16:16:40 UTC |
| Total training time | **556.64 seconds (~9.3 minutes)** |
| Training framework | `unsloth` 2026.2.1 + `trl` SFTTrainer |

#### Loss Curve (Training Progress)

| Step | Training Loss | Validation Loss |
|------|--------------|-----------------|
| 20 | 2.2720 | 2.0583 |
| 40 | 1.1889 | 1.1782 |
| 60 | 1.0475 | **1.0738** |

---

## Performance Metrics

### Quantitative Results

| Metric | Baseline (step 20) | Fine-Tuned (step 60) | Improvement |
|--------|--------------------|----------------------|-------------|
| Training Loss | 2.2720 | 1.0475 | ↓ **54%** |
| Validation Loss | 2.0583 | 1.0738 | ↓ **48%** |
| Perplexity | ~7.83 (est.) | **2.93** | ↓ **63%** |
| ROUGE-1 | — | **0.2945** | — |
| ROUGE-2 | — | **0.1181** | — |
| ROUGE-L | — | **0.2202** | — |

> **Baseline Perplexity**: Since the base model perplexity was not measured before training, the earliest available validation loss (2.0583 at step 20) is used as a conservative baseline estimate, yielding a perplexity of ~7.83.

### Qualitative Summary

After fine-tuning, the model shows clear domain adaptation:

- **Test Case A (Python Loops)**: Fine-tuned model responds with concise, code-first syntax examples matching the CodeAlpaca output style, whereas the base model adds verbose markdown formatting typical of a general assistant.
- **Test Case C (Binary Search)**: Fine-tuned model produces a structured bullet-point explanation aligned with the training data format.
- **Out-of-domain handling**: A keyword-based guardrail in the Gradio interface redirects non-coding questions (e.g., *"What is the capital of Rwanda?"*) with a helpful message.

---

## How to Run

### Option A: Google Colab (Recommended)

Click the **Open in Colab** badge at the top of this README.

**Steps:**
1. Open the notebook in Colab
2. Go to **Runtime → Change runtime type → T4 GPU**
3. Run all cells sequentially (Cell 1 installs all dependencies, ~2–3 minutes)
4. The Gradio ChatInterface launches in the final cell with a public share link valid for 1 week

### Option B: Modal.com (Used for this project)

```bash
# This notebook was trained on Modal.com using their GPU infrastructure
# The notebook runs end-to-end without modification on a Modal T4 instance
```

### Option C: Local (Advanced)

```bash
# Clone the repo
git clone https://github.com/oreste-abizera/growthwave-mentor-gpt.git
cd growthwave-mentor-gpt

# Install dependencies (requires NVIDIA GPU with ≥8 GB VRAM + CUDA)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install "trl<0.9.0" peft accelerate bitsandbytes gradio datasets evaluate rouge_score

# Launch the notebook
jupyter notebook "fine-tuning-pipeline-trained.ipynb"
```

> ⚠️ Local execution requires an NVIDIA GPU with at least 8 GB VRAM and CUDA 11.8+.

---

## Demo

| Resource | Link |
|----------|------|
| 🤗 Hugging Face Spaces | [Growthwave_Mentor_GPT](https://huggingface.co/spaces/orabizera/Growthwave_Mentor_GPT) |
| 🎥 Demo Video | [Watch on YouTube](https://youtu.be/TcN75pUjGl8) |
| 🚀 Live Gradio App | [fc0b04d04f37b9124a.gradio.live](https://fc0b04d04f37b9124a.gradio.live) |
| 📓 Notebook | [Open in Colab](https://colab.research.google.com/github/oreste-abizera/growthwave-mentor-gpt/blob/main/fine-tuning-pipeline-trained.ipynb) |

> **Note**: The Gradio share link expires after 1 week from the training date (2026-02-22). To relaunch, re-run the final cell of the notebook on a GPU.

---

## Example Conversations

### ✅ In-Domain: Python Loops

**User**: Explain how Python for loops work and provide an example

**Mentor-GPT**:
```
For loops are used to iterate through a sequence of items, executing a block
of code multiple times for each item. The syntax for a for loop is:

for variable in iterable:
    block of code

for i in range(5):
    print(i)
```

---

### ✅ In-Domain: Binary Search

**User**: Explain binary search algorithm and when to use it

**Mentor-GPT**:
```
Binary Search Algorithm:
- Input: A sorted array of integers
- Goal: Find an element within the array
- Work flow:
  1. Set the start and end indices to the left and right sides of the array
  2. Compare the target with the middle element
  3. If the target is less than the middle element, search the left half...
```

---

### 🔄 Out-of-Domain: Guardrail Redirect

**User**: What is the capital of Rwanda?

**Mentor-GPT** *(Gradio keyword guardrail)*:
> I'm your coding mentor, so I focus on programming and software engineering questions. Try asking about Python, JavaScript, debugging, algorithms, or code design.

---

## Project Structure

```
growthwave-mentor-gpt/
├── fine-tuning-pipeline-trained.ipynb   # Main notebook — run this end-to-end
└── README.md                            # This file
```

> **Model Weights**: LoRA adapters (~30 MB) are saved as `growthwave_mentor_lora/` inside the runtime during training. They are not committed to this repo due to size. To persist, use `model.push_to_hub("oreste-abizera/growthwave-mentor-gpt")`.

---

## References

- [Unsloth](https://github.com/unslothai/unsloth) — 2x faster LLM fine-tuning
- [PEFT Library](https://github.com/huggingface/peft) — LoRA implementation
- [TRL SFTTrainer](https://github.com/huggingface/trl) — Supervised fine-tuning
- [CodeAlpaca-20k Dataset](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k)
- [Google Gemma Models](https://huggingface.co/google/gemma-2b-it)
- [Modal.com](https://modal.com) — GPU cloud infrastructure for training
