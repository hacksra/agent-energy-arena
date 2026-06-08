import matplotlib.pyplot as plt
import numpy as np
import os

# Data
seeds = ['Seed 42', 'Seed 777', 'Seed 2026']

# Original XGBoost Agent Data
orig_scores = [60.785, 40.35, 61.252]
orig_solvency = [1.0, 0.184, 1.0]
orig_renewable = [0.605, 0.431, 0.609]
orig_time = [6.783, 5.858, 5.55]

# V7 XGBoost Agent Data
v7_scores = [57.317, 51.619, 50.119]
v7_solvency = [0.915, 0.041, 0.69]
v7_renewable = [0.636, 0.638, 0.67]
v7_time = [42.259, 41.885, 47.512]

x = np.arange(len(seeds))
width = 0.35

fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('XGBoost vs XGBoost V7: Performance Comparison (Baseline Scenario)', fontsize=16)

# 1. Final Score
axs[0, 0].bar(x - width/2, orig_scores, width, label='Original XGBoost', color='#1f77b4')
axs[0, 0].bar(x + width/2, v7_scores, width, label='V7 XGBoost', color='#ff7f0e')
axs[0, 0].set_ylabel('Score')
axs[0, 0].set_title('Final Score (Higher is Better)')
axs[0, 0].set_xticks(x)
axs[0, 0].set_xticklabels(seeds)
axs[0, 0].legend()
axs[0, 0].grid(axis='y', linestyle='--', alpha=0.7)

# 2. Solvency
axs[0, 1].bar(x - width/2, orig_solvency, width, label='Original XGBoost', color='#1f77b4')
axs[0, 1].bar(x + width/2, v7_solvency, width, label='V7 XGBoost', color='#ff7f0e')
axs[0, 1].set_ylabel('Solvency')
axs[0, 1].set_title('Solvency / Cash Health (Higher is Better)')
axs[0, 1].set_xticks(x)
axs[0, 1].set_xticklabels(seeds)
axs[0, 1].grid(axis='y', linestyle='--', alpha=0.7)

# 3. Renewable Share
axs[1, 0].bar(x - width/2, orig_renewable, width, label='Original XGBoost', color='#1f77b4')
axs[1, 0].bar(x + width/2, v7_renewable, width, label='V7 XGBoost', color='#ff7f0e')
axs[1, 0].set_ylabel('Renewable Share')
axs[1, 0].set_title('Renewable Energy Share (Higher is Better)')
axs[1, 0].set_xticks(x)
axs[1, 0].set_xticklabels(seeds)
axs[1, 0].grid(axis='y', linestyle='--', alpha=0.7)

# 4. Execution Time
axs[1, 1].bar(x - width/2, orig_time, width, label='Original XGBoost', color='#1f77b4')
axs[1, 1].bar(x + width/2, v7_time, width, label='V7 XGBoost', color='#ff7f0e')
axs[1, 1].set_ylabel('Time (Seconds)')
axs[1, 1].set_title('Execution Time (Lower is Better)')
axs[1, 1].set_xticks(x)
axs[1, 1].set_xticklabels(seeds)
axs[1, 1].grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.subplots_adjust(top=0.92)
output_path = os.path.abspath('xgboost_comparison.png')
plt.savefig(output_path, dpi=150)
print(f"Saved plot to {output_path}")
