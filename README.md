# Qwen2.5-0.5B QLoRA Fine-tuning on SST-2

This repository contains a Jupyter Notebook (`finetune_on_sst2.ipynb`) demonstrating how to fine-tune a lightweight Large Language Model (LLM) for sentiment analysis using **QLoRA** (Quantized Low-Rank Adaptation).

Specifically, it adapts the **Qwen/Qwen2.5-0.5B** model to classify sentences into `positive` or `negative` categories using the **SST-2** (Stanford Sentiment Treebank) dataset.

## 📌 Project Overview
The notebook is designed to be run in Google Colab and covers the complete lifecycle of LLM fine-tuning:
1. **Google Drive Integration**: Mounts Google Drive to save intermediate adapters and the final merged model.
2. **Data Preparation**: Loads the SST-2 dataset from Hugging Face `datasets`, extracts a subset for faster training, and formats the dataset into instruction-based conversational prompts.
3. **Model & Tokenizer Initialization**: Loads the base Qwen2.5-0.5B model in **4-bit quantized format** (to save VRAM) and sets up the tokenizer.
4. **PEFT / LoRA Setup**: Configures Low-Rank Adaptation (LoRA) targeting the attention and feed-forward layers to make training highly efficient.
5. **Supervised Fine-Tuning (SFT)**: Trains the model using the `SFTTrainer` from the `trl` library, implementing learning rate scheduling, evaluation, and automated best-checkpoint saving.
6. **Model Merging**: Merges the trained LoRA adapter weights back into the base model to create a standalone inference model.
7. **Evaluation & Visualization**: Runs inference on a test set using both the base model and the fine-tuned model. Computes classification metrics (Accuracy, Precision, Recall, F1) and visualizes the performance jump comprehensively using `matplotlib`.

## 🛠️ Requirements & Libraries
The code requires a GPU environment (like Google Colab) and the following libraries:
- `transformers`
- `datasets`
- `accelerate`
- `peft`
- `trl`
- `bitsandbytes`
- `torch` & `torchao`

## 🚀 How to Run
1. Open the `finetune_on_sst2.ipynb` notebook in **Google Colab**.
2. Make sure you have a **GPU runtime** enabled (`Runtime > Change runtime type > T4 / L4 GPU`).
3. Run the cells sequentially. The first cell will prompt you to connect your Google Colab environment to your Google Drive. 
4. The notebook will automatically download the dataset, train the model, save artifacts to your Drive (`/content/drive/MyDrive/qwen_sst2_lora`), and display the final performance comparison plot.

## 📊 Evaluation
At the end of the notebook, the script generates text outputs from both the base model and the fine-tuned version, calculates True Positives/Negatives, and displays a bar chart comparing Accuracy, Precision, Recall, and F1 Scores showing how effectively the LoRA fine-tuning adapted the model to the sentiment distribution of the SST-2 dataset.
