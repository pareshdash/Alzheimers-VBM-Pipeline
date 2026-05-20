"""
Step 3: ADNI Machine Learning (Classification)
==============================================
Extracts the volumes and uses a Random Forest Classifier to 
predict if the patient has Alzheimer's Disease (AD) or is Cognitively Normal (CN).
"""

import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from nilearn import datasets, image
from nilearn.maskers import NiftiMasker

def extract_features():
    print("--- Extracting Features from ADNI Scans ---")
    dataset_dir = os.path.join(os.getcwd(), "data", "ADNI")
    derivatives_dir = os.path.join(dataset_dir, "derivatives")
    participants_file = os.path.join(dataset_dir, "participants.tsv")
    
    metadata = pd.read_csv(participants_file, sep='\t')
    
    print("Loading anatomical atlas...")
    cort = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
    sub = datasets.fetch_atlas_harvard_oxford('sub-maxprob-thr25-2mm')
    
    pfc_idx = cort.labels.index('Frontal Pole') 
    l_hippo_idx = sub.labels.index('Left Hippocampus')
    r_hippo_idx = sub.labels.index('Right Hippocampus')
    
    pfc_mask = image.math_img(f'img == {pfc_idx}', img=cort.maps)
    l_hippo_mask = image.math_img(f'img == {l_hippo_idx}', img=sub.maps)
    r_hippo_mask = image.math_img(f'img == {r_hippo_idx}', img=sub.maps)
    hippo_mask = image.math_img('img1 + img2 > 0', img1=l_hippo_mask, img2=r_hippo_mask)
    
    pfc_masker = NiftiMasker(mask_img=pfc_mask).fit()
    hippo_masker = NiftiMasker(mask_img=hippo_mask).fit()
    
    gm_maps = glob.glob(os.path.join(derivatives_dir, "*_GM_map.nii"))
    
    if not gm_maps:
        print("No processed GM maps found! Run Step 2 first.")
        return None
        
    records = []
    for gm_map in gm_maps:
        sub_id = os.path.basename(gm_map).split('_GM_map')[0]
        
        subject_data = metadata[metadata['participant_id'] == sub_id]
        if subject_data.empty:
            continue
            
        diagnosis = subject_data['diagnosis'].values[0]
        
        print(f"Extracting volumes for {sub_id}...")
        pfc_vol = pfc_masker.transform(gm_map).mean()
        hippo_vol = hippo_masker.transform(gm_map).mean()
        
        records.append({
            'participant_id': sub_id,
            'Hippocampus_GMD': hippo_vol,
            'Prefrontal_Cortex_GMD': pfc_vol,
            'Diagnosis': diagnosis
        })
        
    df = pd.DataFrame(records)
    print(f"\nExtracted features for {len(df)} ADNI subjects.")
    
    features_path = os.path.join(dataset_dir, "adni_features.csv")
    df.to_csv(features_path, index=False)
    
    return df

def train_and_evaluate(df):
    if df is None or len(df) < 2:
        return
        
    print("\n--- Training Machine Learning Classifier (AD vs CN) ---")
    
    # We only want AD and CN (drop MCI if present in this subset)
    df = df[df['Diagnosis'].isin(['AD', 'CN'])]
    
    if len(df) == 0:
        print("No AD or CN patients found in extracted data.")
        return
        
    X = df[['Hippocampus_GMD', 'Prefrontal_Cortex_GMD']]
    y = df['Diagnosis']
    
    if len(df) < 5:
        print("Warning: Sample size is extremely small. Fitting model on all data.")
        X_train, y_train = X, y
    else:
        # Split but stratify to keep class balance
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
        except ValueError:
             X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    
    if len(df) >= 5:
        y_pred = rf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Classification Accuracy: {acc * 100:.1f}%")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
    
    print("\n--- Feature Importance (Random Forest Classifier) ---")
    importances = rf.feature_importances_
    for feature, imp in zip(X.columns, importances):
        print(f"{feature}: {imp:.3f}")
        
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.barplot(x=X.columns, y=importances, palette='magma')
    plt.title("Predictive Power for Diagnosing Alzheimer's Disease")
    plt.ylabel("Random Forest Feature Importance")
    plt.savefig("adni_feature_importance.png")
    print("Saved 'adni_feature_importance.png'")

if __name__ == "__main__":
    df = extract_features()
    train_and_evaluate(df)
