import matplotlib.pyplot as plt
import numpy as np
import os

# Data
seeds = ['Seed 42', 'Seed 777', 'Seed 2026']

# Original XGBoost Agent (80 Iters, Small Data)
orig_scores = [60.785, 40.35, 61.252]
orig_solvency = [1.0, 0.184, 1.0]
orig_renewable = [0.605, 0.431, 0.609]

# V7 XGBoost Small (Default Iters, Small Data)
v7_scores = [57.317, 51.619, 50.119]
v7_solvency = [0.915, 0.041, 0.69]
v7_renewable = [0.636, 0.638, 0.67]

# V7 XGBoost Large (25 Iters, 300 Eps Data)
v7_large_scores = [59.472, 39.535, 57.213]
v7_large_solvency = [1.0, 0.041, 1.0]
v7_large_renewable = [0.678, 0.664, 0.674]

x = np.arange(len(seeds))
width = 0.25

fig, axs = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('XGBoost Evolution: Original vs V7 Small vs V7 Large', fontsize=18)

# 1. Final Score
axs[0].bar(x - width, orig_scores, width, label='Original (80 Iters)', color='#1f77b4')
axs[0].bar(x, v7_scores, width, label='V7 Small', color='#ff7f0e')
axs[0].bar(x + width, v7_large_scores, width, label='V7 Large (25 Iters)', color='#2ca02c')
axs[0].set_ylabel('Score')
axs[0].set_title('Final Score')
axs[0].set_xticks(x)
axs[0].set_xticklabels(seeds)
axs[0].legend()
axs[0].grid(axis='y', linestyle='--', alpha=0.7)

# 2. Solvency
axs[1].bar(x - width, orig_solvency, width, label='Original', color='#1f77b4')
axs[1].bar(x, v7_solvency, width, label='V7 Small', color='#ff7f0e')
axs[1].bar(x + width, v7_large_solvency, width, label='V7 Large', color='#2ca02c')
axs[1].set_ylabel('Solvency')
axs[1].set_title('Solvency (Cash Health)')
axs[1].set_xticks(x)
axs[1].set_xticklabels(seeds)
axs[1].grid(axis='y', linestyle='--', alpha=0.7)

# 3. Renewable Share
axs[2].bar(x - width, orig_renewable, width, label='Original', color='#1f77b4')
axs[2].bar(x, v7_renewable, width, label='V7 Small', color='#ff7f0e')
axs[2].bar(x + width, v7_large_renewable, width, label='V7 Large', color='#2ca02c')
axs[2].set_ylabel('Renewable Share')
axs[2].set_title('Renewable Energy Grid Share')
axs[2].set_xticks(x)
axs[2].set_xticklabels(seeds)
axs[2].grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.subplots_adjust(top=0.88)
output_path = os.path.abspath('xgboost_comparison_3.png')
plt.savefig(output_path, dpi=150)
print(f"Saved plot to {output_path}")
