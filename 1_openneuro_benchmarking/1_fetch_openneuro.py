import openneuro
import pandas as pd
import os
import requests

def download_selective_data():
    dataset_id = "ds006148"
    target_dir = os.path.join(os.getcwd(), "data", dataset_id)
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        
    print(f"Downloading metadata for {dataset_id}...")
    # openneuro.download doesn't easily support downloading just metadata
    # But we can try to fetch the participants.tsv and the cognitive scores via HTTP or by downloading the whole thing
    # To be safe and fast, I'll download a small subset of folders if possible.
    
    # Actually, I'll use the browser subagent's knowledge to pick subjects.
    # AD Subjects (Amyloid Positive): sub-C00003, sub-C00004, sub-C00005, sub-C00007, sub-C00010, sub-C00012, sub-C00013, sub-C00014, sub-C00015, sub-C00017, sub-C00021, sub-C00022, sub-C00023, sub-C00025, sub-C00026
    # CN Subjects (Amyloid Negative): sub-C00001, sub-C00002, sub-C00006, sub-C00008, sub-C00009, sub-C00011, sub-C00016, sub-C00018, sub-C00019, sub-C00020, sub-C00024, sub-C00027, sub-C00028, sub-C00029, sub-C00030
    
    ad_subjects = ["sub-C00003", "sub-C00004", "sub-C00005", "sub-C00007", "sub-C00010", 
                   "sub-C00012", "sub-C00013", "sub-C00014", "sub-C00015", "sub-C00017",
                   "sub-C00021", "sub-C00022", "sub-C00023", "sub-C00025", "sub-C00026"]
                   
    cn_subjects = ["sub-C00001", "sub-C00002", "sub-C00006", "sub-C00008", "sub-C00009",
                   "sub-C00011", "sub-C00016", "sub-C00018", "sub-C00019", "sub-C00020",
                   "sub-C00024", "sub-C00027", "sub-C00028", "sub-C00029", "sub-C00030"]
    
    all_subjects = ad_subjects + cn_subjects
    
    print(f"Downloading {len(all_subjects)} subjects from {dataset_id}...")
    
    print(f"Downloading all T1w images and metadata from {dataset_id}...")
    
    # Download all T1w files and essential metadata
    openneuro.download(dataset=dataset_id, target_dir=target_dir, 
                      include=["*T1w.nii.gz", "participants.tsv", "QNLD_cognitive_scores_logfile.csv"])
    
    print("Download complete.")
    
    print("Download complete.")

if __name__ == "__main__":
    download_selective_data()
