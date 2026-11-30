# AWGAN Residue Graph Augmentation and Prediction

This project uses `AWGAN2.1.py` to augment minority-class nodes in protein residue graphs, followed by graph neural network training and prediction. This README covers the four scripts listed below.

## Project Files

| File | Purpose |
| --- | --- |
| `extract_seq_feat2.py` | Extract and concatenate per-residue ESM2 and ProtT5 features, saved as `.npz` files |
| `feat.aling0.7_3.py` | Build KNN residue graphs using a hybrid distance, with `k=3` by default |
| `AWGAN2.1.py` | Train a minority-class probability predictor, filter noise, train AWGAN, and save augmented graphs |
| `predict1.py` | Train the graph model, select a threshold on the validation set, and evaluate and export predictions on an independent test set |
| `Raw_data/` | Protein sequences and per-residue labels |
| `requirements.txt` | Third-party dependencies for the four scripts |
| `.gitignore` | Exclude local caches, model weights, and generated outputs |

Workflow: raw sequences → feature extraction → graph construction → AWGAN augmentation of training graphs → graph model training and evaluation. Test data undergo feature extraction and graph construction only.

## Environment and Installation

Install the dependencies in a separate Python environment:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` lists dependencies based on the scripts' imports. Package versions have not been locked or validated through a complete training run. To reproduce an experiment, record the actual Python, package, PyTorch, and CUDA versions used.

- Feature extraction requires CUDA. Install a CUDA-enabled PyTorch build suitable for your machine.
- `AWGAN2.1.py` uses CUDA when available and otherwise uses the CPU.
- `predict1.py` uses the CPU by default. Set the `PREDICT_DEVICE` environment variable to `cuda` or `auto` to select another device.
- The first feature extraction run downloads `esm2_t36_3B_UR50D` and `Rostlab/prot_t5_xl_uniref50`. Allow sufficient disk space for model caches and features, as well as sufficient RAM and GPU memory.
- Graph operations are implemented in PyTorch; `torch-geometric` is not required.

Check CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Data Format

Feature extraction accepts **three-line or four-line records**. Record boundaries are identified by headers beginning with `>`, so both formats may appear in the same file. Blank lines are ignored, and sequences are converted to uppercase. Each sequence must occupy a single line.

Three-line example:

```text
>example_A
ACDEFG
001010
```

Four-line example:

```text
>example_A
ACDEFG
001010
000010
```

Feature extraction reads only the identifier and sequence. It does not use the labels or interpret the meaning of the two label lines. Each record must contain an identifier, a sequence, and one or two label lines. Empty files, missing headers, and invalid record lengths raise errors.

**Downstream label format:** The label readers in `AWGAN2.1.py` and `predict1.py` require three-line records: an identifier, a sequence, and one line of binary labels. Label length must match sequence length, and identifiers must match the corresponding graphs. For four-line source data, select the label line appropriate to the experiment and save a separate three-line label file. Feature extraction can still use the original four-line file.

For example, `PDNA-543-train.txt` and `PDNA-224-test.txt` contain three-line records and can be used directly in the workflow below. Document the data source, dataset splits, and label definitions when sharing data.

## Usage Example

The following example uses `PDNA-543-train.txt` for training, `PDNA-224-test.txt` for testing, and concatenated ESM2 + ProtT5 features. Run all commands from the project root. Directory names distinguish experiment configurations; they do not automatically select a feature type.

Some scripts contain machine-specific absolute paths. Configure the paths and arguments below before running the workflow. The four scripts' default directories are not guaranteed to connect correctly when run in sequence.

### 1. Extract Training and Test Features

Set these entries in `CONFIG` at the top of `extract_seq_feat2.py`:

```python
"input_file": "Raw_data/PDNA-543-train.txt",
"output_dir": "data/feature/seq543_concat_esm2_prott5",
```

Run:

```bash
python extract_seq_feat2.py
```

Then change the same two entries to:

```python
"input_file": "Raw_data/PDNA-224-test.txt",
"output_dir": "data/feature/seq224_concat_esm2_prott5",
```

Run `python extract_seq_feat2.py` again. Training and test features must use the same models, representation layers, and concatenation method. Input and output paths are configured through `CONFIG`; the script does not provide corresponding command-line arguments.

### 2. Build Training and Test Graphs

```bash
python feat.aling0.7_3.py --feature-dir data/feature/seq543_concat_esm2_prott5 --output-dir data/graph/seq543_concat_knn3_mix07 --k 3
python feat.aling0.7_3.py --feature-dir data/feature/seq224_concat_esm2_prott5 --output-dir data/graph/seq224_concat_knn3_mix07 --k 3
```

Neighbors are selected using `0.7 × cosine distance + 0.3 × Euclidean distance`. The script creates bidirectional edges with an initial weight of 1. The current implementation does not add edges between consecutive sequence residues. The `0.7` in the script filename is a distance mixing coefficient, not a similarity threshold.

### 3. Augment Training Graphs with AWGAN2.1

```bash
python AWGAN2.1.py --graph-dir data/graph/seq543_concat_knn3_mix07 --label-file Raw_data/PDNA-543-train.txt --output-dir data/graph_aug/seq543_concat_awgan21_knn3_ratio1_1 --target-majority-per-minority 1 --k 3 --seed 42
```

Explicit path arguments override the machine-specific defaults in `AWGAN2.1.py`. The augmentation stage trains a minority-class probability predictor, combines Local Outlier Factor and One-Class SVM to filter minority-class noise, and trains the generator. Generated nodes connect to original nodes according to the hybrid distance. New edge weights use the minority-class probabilities returned by the classifier.

Main arguments and their defaults:

| Argument | Default | Description |
| --- | --- | --- |
| `--graph-dir` | `DEFAULT_GRAPH_DIR` in the source | Input training graph directory |
| `--label-file` | `DEFAULT_LABEL_FILE` in the source | Training labels in three-line format |
| `--output-dir` | `DEFAULT_OUTPUT_DIR` in the source | Output directory for augmented graphs |
| `--minority-label` | `1` | Minority-class label |
| `--majority-label` | `0` | Majority-class label |
| `--target-majority-per-minority` | `1` | Target majority-to-minority ratio; 1 specifies a target of 1:1 |
| `--k` | `3` | Number of original neighbors per generated node, limited by the number of original nodes |
| `--latent-dim` | `16` | Generator noise dimension |
| `--gan-epochs` | `100` | Number of AWGAN training epochs |
| `--classifier-epochs` | `50` | Maximum predictor training epochs; early stopping may apply |
| `--batch-size` | `256` | Batch size used during training and generation |
| `--seed` | `42` | Random seed |

The target ratio is computed separately for each graph. The program only adds minority-class nodes and does not remove nodes from graphs that already meet the target, so the final ratio may differ from the target. Class arguments must match the binary labels in the data, and the ratio argument must be a positive integer.

Display all arguments:

```bash
python AWGAN2.1.py --help
```

### 4. Train and Evaluate the Graph Model

Set these constants at the top of `predict1.py`:

```python
TRAIN_GRAPH_DIR = "data/graph_aug/seq543_concat_awgan21_knn3_ratio1_1"
TEST_GRAPH_DIR = "data/graph/seq224_concat_knn3_mix07"
TEST_LABEL_FILE = "Raw_data/PDNA-224-test.txt"
OUTPUT_DIR = "data/predict"
```

Keep the subsequent code that constructs output file paths from `OUTPUT_DIR`, then run:

```bash
python predict1.py
```

To select the GPU in PowerShell:

```powershell
$env:PREDICT_DEVICE = "cuda"
python predict1.py
```

This script includes model training. It splits proteins into training and validation sets, trains with the default seeds `42`, `43`, and `44`, selects the model and threshold using validation MCC, and evaluates the independent test set. Some dataset names in the logs are fixed text; use the configured input paths to identify the actual datasets.

In the current implementation, training data are augmented before the prediction script splits proteins into training and validation sets. For a strictly independent validation evaluation, split the data before augmentation and fit the augmentation models only on the training portion.

## Outputs

- Feature `.npz` files contain `pdb_id`, `chain`, `seq`, and `seq_feat`.
- Original graph `.npz` files contain residue features, `edge_index`, `edge_weight`, and related fields.
- Augmented graph `.npz` files additionally contain `y`, `generated_mask`, `new_node_minority_prob`, and related fields. Generated nodes are feature vectors, not newly generated amino acid sequences; `seq` still describes the original residues.
- The prediction directory contains models for individual seeds, the best model across seeds, seed run records, and per-residue prediction CSV files. Some output filenames retain `copy` or `seq129`; these names do not determine which data are processed.

## Parser Checks

After installing the dependencies, run:

```bash
python -m unittest discover -s tests -v
```

These checks cover three-line, four-line, and mixed records; blank lines and a byte order mark (BOM); malformed records; and compatibility with the original `parse_four_line_format` entry point. They do not download models or start training.

## Contact

Ling Cheng  
Email: [3193429440@qq.com]
