import os
import json
import zipfile
import requests
import cv2
import torch
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Force headless image generation without GUI/Qt display dependencies
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    confusion_matrix, classification_report, cohen_kappa_score, 
    accuracy_score, mean_absolute_error, r2_score
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set publication style formatting for all Matplotlib/Seaborn plots
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14
})

# Restrict PyTorch CPU threading to physical cores on APU
torch.set_num_threads(8)

print("\n" + "="*80)
print(" STARTING GREEN SPACE MAPPING PIPELINE WITH FILTERED GROUND TRUTH DATA ")
print("="*80)

# ==============================================================================
# 1. SETUP AND DATA EXTRACTION
# ==============================================================================

print("\n[STEP 1/6] Initializing Environment and Data Paths...")
filtered_csv_path = 'filtered_ground_truth.csv'
sentinel_csv_path = 'sentinel_sampled_values.csv'

# ==============================================================================
# 2. LOAD PRE-FILTERED GROUND-TRUTH DATA
# ==============================================================================

print("\n[STEP 2/6] Loading Pre-Filtered Ground-Truth Data...")
if os.path.exists(filtered_csv_path):
    surface_df = pd.read_csv(filtered_csv_path)
    print(f" -> Successfully loaded {len(surface_df)} pre-filtered observations from '{filtered_csv_path}'.")
else:
    raise FileNotFoundError(f"Could not find '{filtered_csv_path}'. Please place it in the working directory.")

# Ensure required columns exist
required_cols = ['impervious_pct', 'grass_pct', 'canopy_pct', 'dominant_class', 'lat', 'lon']
for col in required_cols:
    if col not in surface_df.columns:
        raise ValueError(f"Missing required column '{col}' in '{filtered_csv_path}'")

# ==============================================================================
# 3. QUALITATIVE OVERLAYS NOTICE
# ==============================================================================

print("\n[STEP 3/6] Bypassing raw image segmentation loop (using pre-filtered CSV)...")
qualitative_samples = {}  # Skipped as images were pre-filtered into CSV

# ==============================================================================
# 4. SATELLITE DATA FUSION
# ==============================================================================

print("\n[STEP 4/6] Fusing Filtered Ground Truth with Sentinel-2 Satellite Observations...")

if os.path.exists(sentinel_csv_path):
    sval_df = pd.read_csv(sentinel_csv_path)
    print(f" -> Sentinel-2 sampled values file '{sentinel_csv_path}' loaded.")
else:
    sval_df = pd.DataFrame(columns=['lat', 'lon', 'ndvi_mean', 'savi_mean'])
    print(f" -> [NOTICE] '{sentinel_csv_path}' not found. Using empty structure.")

# Align coordinate rounding precision for merge key
surface_df['lat_r'] = surface_df['lat'].round(5)
surface_df['lon_r'] = surface_df['lon'].round(5)
sval_df['lat_r'] = sval_df['lat'].round(5)
sval_df['lon_r'] = sval_df['lon'].round(5)

# Merge filtered ground truth with satellite indices
merged_df = pd.merge(surface_df, sval_df, on=['lat_r', 'lon_r'], how='inner').dropna(subset=['ndvi_mean', 'savi_mean'])
merged_df.to_csv('merged_ground_satellite.csv', index=False)

print(f" -> Pre-filtered ground-truth records loaded: {len(surface_df)}")
print(f" -> Matched Sentinel-2 pixels: {len(merged_df)}")

# ==============================================================================
# 5. SATELLITE MODEL TRAINING & EVALUATION
# ==============================================================================

print("\n[STEP 5/6] Training & Evaluating Satellite Models...")

if not merged_df.empty and len(merged_df) >= 10:
    X = merged_df[['ndvi_mean', 'savi_mean']].values
    y_cls = merged_df['dominant_class'].values
    y_reg = merged_df['canopy_pct'].values

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls if len(np.unique(y_cls)) > 1 else None
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Classification Model
    cls_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    cls_model.fit(X_train_scaled, y_cls_train)
    y_cls_pred = cls_model.predict(X_test_scaled)

    # Regression Model
    reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
    reg_model.fit(X_train_scaled, y_reg_train)
    y_reg_pred = reg_model.predict(X_test_scaled)

    cls_acc = accuracy_score(y_cls_test, y_cls_pred)
    cls_kappa = cohen_kappa_score(y_cls_test, y_cls_pred)
    reg_r2 = r2_score(y_reg_test, y_reg_pred)
    reg_mae = mean_absolute_error(y_reg_test, y_reg_pred)

    print(f" -> Dominant Cover Accuracy: {cls_acc*100:.2f}% | Cohen's Kappa: {cls_kappa:.4f}")
    print(f" -> Canopy % Regression R^2:  {reg_r2:.4f} | MAE: {reg_mae:.2f}%")
else:
    print(" -> [NOTICE] Insufficient matched Sentinel-2 records to train model.")
    y_cls_test, y_cls_pred, y_reg_test, y_reg_pred = [], [], [], []
    reg_mae, reg_r2 = 0.0, 0.0

# ==============================================================================
# 6. GENERATE PUBLICATION-READY FIGURES & STATISTICAL REPORT
# ==============================================================================

print("\n[STEP 6/6] Generating Publication-Ready Figures & Final Report...")

# --- FIGURE 1: Ground-Level Land Cover Distribution (Density Estimation) ---
if not surface_df.empty:
    plt.figure(figsize=(8, 5))
    sns.kdeplot(data=surface_df[['impervious_pct', 'grass_pct', 'canopy_pct']],
                fill=True, common_norm=False, palette=['#e74c3c', '#2ecc71', '#27ae60'], alpha=0.4)
    plt.title('Figure 1: Distribution of SAM/CLIP Ground Cover Estimates (Filtered)', fontweight='bold', pad=12)
    plt.xlabel('Ground Coverage Percentage (%)')
    plt.ylabel('Density Distribution')
    plt.xlim(0, 100)
    plt.legend(title='Land Cover', labels=['Impervious Surface', 'Grass / Lawn', 'Tree Canopy'])
    plt.tight_layout()
    plt.savefig('fig1_ground_cover_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" -> Generated Figure 1: Ground Cover Distribution (fig1_ground_cover_distribution.png)")

if not merged_df.empty and len(y_cls_test) > 0:
    # --- FIGURE 2: Satellite Index Correlation vs. Canopy % ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.regplot(data=merged_df, x='ndvi_mean', y='canopy_pct', ax=axes[0],
                color='#27ae60', scatter_kws={'alpha': 0.4, 's': 25}, line_kws={'color': '#1e8449', 'linewidth': 2})
    axes[0].set_title('(a) Sentinel-2 NDVI vs Ground Canopy %', fontweight='bold')
    axes[0].set_xlabel('Mean NDVI')
    axes[0].set_ylabel('SAM/CLIP Canopy Coverage (%)')
    axes[0].set_ylim(-5, 105)

    sns.regplot(data=merged_df, x='savi_mean', y='canopy_pct', ax=axes[1],
                color='#2980b9', scatter_kws={'alpha': 0.4, 's': 25}, line_kws={'color': '#1b4f72', 'linewidth': 2})
    axes[1].set_title('(b) Sentinel-2 SAVI vs Ground Canopy %', fontweight='bold')
    axes[1].set_xlabel('Mean SAVI')
    axes[1].set_ylabel('SAM/CLIP Canopy Coverage (%)')
    axes[1].set_ylim(-5, 105)

    plt.tight_layout()
    plt.savefig('fig2_satellite_index_correlations.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" -> Generated Figure 2: Satellite Index Correlations (fig2_satellite_index_correlations.png)")

    # --- FIGURE 3: Regression Performance (Observed vs Predicted Canopy %) ---
    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_reg_test, y_reg_pred, alpha=0.5, color='#2e86c1', edgecolors='k', linewidth=0.5, s=40)
    plt.plot([0, 100], [0, 100], 'r--', linewidth=1.5, label='1:1 Line (Perfect Fit)')
    
    m, b = np.polyfit(y_reg_test, y_reg_pred, 1)
    plt.plot(np.array([0, 100]), m*np.array([0, 100]) + b, color='black', linestyle='-', linewidth=1.5, label='Model Fit Line')

    plt.title('Figure 3: Observed vs. Predicted Canopy Coverage', fontweight='bold', pad=12)
    plt.xlabel('Observed Ground Canopy % (Filtered SAM/CLIP)')
    plt.ylabel('Predicted Canopy % (Sentinel-2 RF Regressor)')
    plt.xlim(-5, 105)
    plt.ylim(-5, 105)
    
    stats_text = f'$R^2 = {reg_r2:.3f}$\n$MAE = {reg_mae:.2f}\\%$'
    plt.gca().text(0.05, 0.92, stats_text, transform=plt.gca().transAxes,
                   fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.9))
    
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('fig3_canopy_regression_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" -> Generated Figure 3: Regression Performance Plot (fig3_canopy_regression_performance.png)")

    # --- FIGURE 4: Dual Confusion Matrix ---
    cm = confusion_matrix(y_cls_test, y_cls_pred, labels=[0, 1, 2])
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels_cm = ['Non-Veg', 'Grass', 'Canopy']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=labels_cm, yticklabels=labels_cm, cbar=False)
    axes[0].set_title('(a) Sample Count Matrix', fontweight='bold')
    axes[0].set_xlabel('Predicted Cover Class')
    axes[0].set_ylabel('Ground Truth Class')

    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Greens', ax=axes[1],
                xticklabels=labels_cm, yticklabels=labels_cm, cbar=False)
    axes[1].set_title('(b) Normalized Recall Matrix', fontweight='bold')
    axes[1].set_xlabel('Predicted Cover Class')
    axes[1].set_ylabel('Ground Truth Class')

    plt.tight_layout()
    plt.savefig('fig4_confusion_matrix_dual.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" -> Generated Figure 4: Dual Confusion Matrix (fig4_confusion_matrix_dual.png)")

    # --- FIGURE 5: Random Forest Feature Importance ---
    importances = cls_model.feature_importances_
    feat_df = pd.DataFrame({'Feature': ['NDVI Mean', 'SAVI Mean'], 'Importance': importances})

    plt.figure(figsize=(6, 3.5))
    sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis')
    plt.title('Figure 5: Random Forest Feature Importances', fontweight='bold', pad=12)
    plt.xlabel('Gini Importance Score')
    plt.xlim(0, 1.0)
    plt.tight_layout()
    plt.savefig('fig5_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" -> Generated Figure 5: Feature Importances (fig5_feature_importance.png)")

# --- WRITE TEXTUAL REPORT ---
report_lines = []
report_lines.append("================================================================================")
report_lines.append("          FILTERED GREEN SPACE MAPPING PIPELINE: STATISTICAL REPORT             ")
report_lines.append("================================================================================")
report_lines.append(f"Date/Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append(f"Total Filtered Ground Observations Input: {len(surface_df)}")
report_lines.append(f"Matched Sentinel-2 Pairs: {len(merged_df)}")
report_lines.append("--------------------------------------------------------------------------------\n")

if not surface_df.empty:
    report_lines.append("1. GROUND TRUTH LAND COVER DISTRIBUTION (SAM/CLIP Filtered)")
    report_lines.append("--------------------------------------------------------------------------------")
    stats_df = surface_df[['impervious_pct', 'grass_pct', 'canopy_pct']].describe().T
    stats_df = stats_df[['mean', 'std', 'min', '50%', 'max']].rename(columns={'50%': 'median'})
    report_lines.append(stats_df.to_string())
    report_lines.append("\n")

if len(y_cls_test) > 0:
    target_names = ['Non-Vegetation (0)', 'Grass/Lawn (1)', 'Dense Canopy (2)']
    present_classes = np.unique(np.concatenate([y_cls_test, y_cls_pred]))
    present_target_names = [target_names[i] for i in present_classes]

    report_lines.append("2. DOMINANT GROUND COVER CLASSIFICATION METRICS (Satellite Model)")
    report_lines.append("--------------------------------------------------------------------------------")
    report_lines.append(f"Overall Dominant Cover Accuracy:    {accuracy_score(y_cls_test, y_cls_pred)*100:.2f}%")
    report_lines
