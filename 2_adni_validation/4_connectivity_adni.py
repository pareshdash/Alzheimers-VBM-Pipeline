"""
Step 4: ADNI Structural Covariance
==================================
Builds separate structural covariance networks for the AD group and the CN group 
to visualize the breakdown of neural networks.
"""

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def build_covariance_network():
    print("--- Structural Covariance Mapping (AD vs CN) ---")
    dataset_dir = os.path.join(os.getcwd(), "data", "ADNI")
    features_path = os.path.join(dataset_dir, "adni_features.csv")
    
    if not os.path.exists(features_path):
        print("Error: adni_features.csv not found.")
        return
        
    df = pd.read_csv(features_path)
    
    ad_df = df[df['Diagnosis'] == 'AD'][['Hippocampus_GMD', 'Prefrontal_Cortex_GMD']]
    cn_df = df[df['Diagnosis'] == 'CN'][['Hippocampus_GMD', 'Prefrontal_Cortex_GMD']]
    
    print(f"AD Subjects: {len(ad_df)} | CN Subjects: {len(cn_df)}")
    
    from scipy.stats import pearsonr
    
    ad_corr, ad_p = pearsonr(ad_df['Hippocampus_GMD'], ad_df['Prefrontal_Cortex_GMD'])
    cn_corr, cn_p = pearsonr(cn_df['Hippocampus_GMD'], cn_df['Prefrontal_Cortex_GMD'])
    
    ad_cov = ad_df.corr()
    cn_cov = cn_df.corr()
    
    print("\nAD Covariance Matrix:")
    print(ad_cov)
    print(f"AD p-value: {ad_p:.4e}")
    
    print("\nCN Covariance Matrix:")
    print(cn_cov)
    print(f"CN p-value: {cn_p:.4e}")
    
    # Plot side-by-side heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # CN Annotations
    cn_annot = cn_cov.copy().astype(str)
    cn_annot.iloc[0, 1] = f"{cn_corr:.2f}\np={cn_p:.2e}"
    cn_annot.iloc[1, 0] = f"{cn_corr:.2f}\np={cn_p:.2e}"
    
    sns.heatmap(cn_cov, annot=cn_annot, fmt="", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0], cbar=False)
    axes[0].set_title(f"Healthy Controls (CN)\nr={cn_corr:.2f}, p={cn_p:.2e}")
    
    # AD Annotations
    ad_annot = ad_cov.copy().astype(str)
    ad_annot.iloc[0, 1] = f"{ad_corr:.2f}\np={ad_p:.2e}"
    ad_annot.iloc[1, 0] = f"{ad_corr:.2f}\np={ad_p:.2e}"
    
    sns.heatmap(ad_cov, annot=ad_annot, fmt="", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title(f"Alzheimer's Disease (AD)\nr={ad_corr:.2f}, p={ad_p:.2e}")
    
    plt.suptitle("Structural Covariance Breakdown: CN vs AD")
    plt.tight_layout()
    plt.savefig("adni_connectivity_heatmap.png")
    print("\nSaved 'adni_connectivity_heatmap.png'")

if __name__ == "__main__":
    build_covariance_network()
