# Attention From Scratch (NumPy)
 
Core ideas of *Attention Is All You Need* (Vaswani et al., 2017) in ~100 lines. No deep learning framework.
 
- Scaled dot-product attention: `softmax(QK^T / sqrt(d_k)) V`
- Multi-head attention
- Sinusoidal positional encoding
- Demo: how the word "it" attends to "animal" (heatmap)
 
```bash
pip install numpy matplotlib
python attention.py
```
 
Note: the demo uses hand-set projection weights to make the mechanism visible. In a real Transformer, W_q, W_k, W_v are learned during training.
 