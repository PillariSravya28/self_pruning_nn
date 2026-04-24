# Self-Pruning Neural Network

## Overview
This project implements a neural network that learns to prune its own weights during training.

## Idea
Each weight has a learnable gate (0–1).  
If gate → 0 → connection removed.

## Loss Function
Total Loss = CrossEntropy + λ × Sparsity Loss

Sparsity Loss = sum of gate values

L1 penalty encourages many gates → 0 → sparse network

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-5   | High    | Low      |
| 1e-4   | Medium  | Medium   |
| 1e-3   | Lower   | High     |

## Run

```bash
pip install -r requirements.txt
python train.py