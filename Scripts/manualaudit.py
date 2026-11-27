import pandas as pd
from sklearn.metrics import cohen_kappa_score

df = pd.read_csv("../Data/manual_audit_sample_100.csv")

# Adjust 'dominant_class' if your SAM/CLIP prediction column has a different name
y_true = df["human_dominant_class"].astype(int)
y_pred = df["dominant_class"].astype(int)

macro_pct = df["is_macro_closeup"].mean() * 100
agree_all = (y_true == y_pred).mean() * 100
kappa_all = cohen_kappa_score(y_true, y_pred)

# Agreement & kappa restricted to images whose true class is in {0, 1, 2}
valid = y_true.isin([0, 1, 2])
agree_3cls = (y_true[valid] == y_pred[valid]).mean() * 100
kappa_3cls = cohen_kappa_score(y_true[valid], y_pred[valid])

# Grass (1) <-> Canopy (2) swaps
veg_swap = ((y_true == 1) & (y_pred == 2)) | ((y_true == 2) & (y_pred == 1))
veg_swap_pct_all = veg_swap.mean() * 100
veg_swap_pct_err = (veg_swap.sum() / (y_true != y_pred).sum()) * 100

# Non-target ("Other") images forced into one of the 3 closed prompts
other_absorbed_pct = (y_true == 3).mean() * 100

print(f"1. Macro close-ups:           {macro_pct:.1f}% ({df['is_macro_closeup'].sum()}/100)")
print(f"2. Zero-shot agreement (all): {agree_all:.1f}%, kappa = {kappa_all:.3f}")
print(f"   Zero-shot agreement (3-cl):{agree_3cls:.1f}%, kappa = {kappa_3cls:.3f} (n={valid.sum()})")
print(f"3. Veg sub-class confusion:   {veg_swap_pct_all:.1f}% of all images ({veg_swap_pct_err:.1f}% of errors)")
print(f"4. 'Other' absorbed by 3-cls: {other_absorbed_pct:.1f}% ({(y_true == 3).sum()}/100)")
