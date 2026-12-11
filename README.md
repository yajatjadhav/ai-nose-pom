# 🧪 AI Nose: Molecular Odor Predictor (Principal Odor Map GNN)

A PyTorch Message Passing Neural Network (MPNN) that predicts human olfactory descriptors across **138 scent classes** directly from molecular SMILES structures, inspired by Google Research's *Principal Odor Map (POM)* and the OpenPOM dataset.

## Highlights
- **Architecture:** Pure-PyTorch GRU Message Passing Neural Network mapping atom/bond graphs into a 256-dim POM embedding space.
- **Dataset & Splitting:** Trained on ~4,983 curated molecules (GoodScents + Leffingwell) using Bemis-Murcko **Scaffold Splitting**, achieving **0.744 Macro ROC-AUC** on unseen scaffolds.
- **Interactive Aroma Blender:** Linear interpolation in 256-dim POM embedding space to simulate multi-molecule scent mixtures.
