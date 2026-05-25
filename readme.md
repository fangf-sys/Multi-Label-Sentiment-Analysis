# Chinese Multi-label Emotion Classification with BERT

A complete implementation for multi-label emotion classification on Chinese text comments using BERT (RoBERTa-wwm-ext). This model classifies text into 9 emotion categories: humor, suspense, touched, irritative, horror, despondent, ironic, aesthetic, and satisfaction.

---

## Table of Contents
- [Requirements](#requirements)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Model Training](#model-training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Results Interpretation](#results-interpretation)
- [Troubleshooting](#troubleshooting)

---

## 🔧 Requirements

### Hardware Requirements
- **GPU**: NVIDIA GPU with at least 8GB VRAM (recommended)
- **RAM**: 16GB or higher
- **Storage**: 10GB free space

### Software Environment
- **Python**: 3.8+
- **CUDA**: 11.0+ (for GPU training)
- **Operating System**: Linux/Ubuntu (recommended), macOS, or Windows (with WSL2)

---

##  Installation

### Option 1: Local Installation (with Conda)

```bash
# Clone repository
git clone <your-repo-url>
cd emotion-classification

# Create environment
conda create -n emotion_classification python=3.9
conda activate emotion_classification

# Install PyTorch (choose version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install transformers datasets scikit-learn matplotlib seaborn pandas numpy
```

### Option 2: requirements.txt

```bash
pip install -r requirements.txt
```

### Option 3: Kaggle / Google Colab

- Kaggle: Enable GPU (P100 / T4)
- Colab: Runtime → GPU
Data Preparation
Input Data Format

Your CSV file should look like:

| Comment         | humor | suspense | touched | irritative | horror | despondent | ironic | aesthetic | satisfaction |
|----------------|-------|----------|---------|------------|--------|-------------|--------|-----------|--------------|
| Text comment 1 | 1     | 0        | 1       | 0          | 0      | 0           | 0      | 1         | 0            |
| Text comment 2 | 0     | 1        | 0       | 0          | 1      | 0           | 0      | 0         | 0            |

Data Requirements
Text column: Chinese comments
Label columns: Binary (0/1)
Encoding: UTF-8
Missing values: Filled with 0 automatically
Custom Data Path
data_path = '/your/data/path/your_file.csv'
Model Training
Run Training
python train_emotion_model.py
Key Training Parameters
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    warmup_steps=100,
    weight_decay=0.01,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="micro_f1",
    fp16=True,
)
Training Output
Loss per step
Evaluation per epoch
Best model saved automatically
### Evaluation
Metrics
Micro F1 Score
Macro F1 Score
Accuracy
Sample Output
eval_loss: 0.2345
eval_micro_f1: 0.8765
eval_macro_f1: 0.8456
eval_accuracy: 0.8234
eval_runtime: 45.23
Visualization

The script generates:

ROC Curves (roc_curves.png)
PR Curves (pr_curves.png)
Confusion Matrices (confusion_matrices.png)
Radar Chart (emotion_radar.png)
Output Files
final_model/
├── config.json
├── pytorch_model.bin
├── tokenizer_config.json
├── vocab.txt
└── special_tokens_map.json

paper_figures/
├── roc_curves.png
├── pr_curves.png
├── confusion_matrices.png
└── emotion_radar.png

final_model.tar.gz
paper_figures.tar.gz
Results Interpretation
Performance Guide
Metric Range	Interpretation
Micro F1 > 0.85	Excellent performance
0.75 - 0.85	Good performance
0.65 - 0.75	Moderate performance
< 0.65	Needs improvement
### Common Issues
Issue	Cause	Solution
Low F1 Score	Imbalanced labels	Adjust threshold / class weights
Overfitting	Too many epochs	Reduce epochs / add dropout
Slow training	Large dataset	Increase batch size
Memory error	Sequence too long	Reduce max_length
### Troubleshooting
CUDA Out of Memory
per_device_train_batch_size=4
Slow CPU Training
model_name = "bert-base-chinese"
max_length = 128
### Import Errors
pip list | grep -E "torch|transformers|sklearn|matplotlib"
Data Issues
import os
print(os.path.exists(data_path))
print(df.head())

### Quick Start Checklist
- [ ] Install Python 3.8+
- [ ] Install CUDA (optional)
- [ ] Create conda environment
- [ ] Install dependencies
- [ ] Prepare CSV data
- [ ] Update data_path
- [ ] Run training
- [ ] Check metrics
- [ ] Review visualizations
### Support
Check troubleshooting section
Verify CUDA: nvcc --version
Check GPU: nvidia-smi
Review logs in ./logs/ directory

### If you use this code, please cite:
  @software{emotion_classification_bert,
  author = {Feiyang Fang},
  title = {Chinese Multi-label Emotion Classification with BERT},
  year = {2026},
  url = {your-repo-url}
}