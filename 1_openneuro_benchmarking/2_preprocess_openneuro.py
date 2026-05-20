"""
Step 2: Pre-processing
============================================
Loops through the downloaded subjects and processes their raw T1w scans.
"""

import numpy as np
import nibabel as nib
from nilearn import datasets, image
import scipy.ndimage as ndi
from sklearn.cluster import KMeans
import os
import glob

def skull_strip_and_segment(raw_t1_path, output_dir):
    print(f"Processing: {os.path.basename(raw_t1_path)}")
    img = nib.load(raw_t1_path)
    data = img.get_fdata()
    
    # 1. Skull Stripping
    # Step 1: Thresholding at the 25th percentile of positive voxel intensities
    threshold = np.percentile(data[data > 0], 25)
    mask = data > threshold
    
    # Step 2: Applying morphological binary erosion (2 iterations) to disconnect skull and scalp
    mask = ndi.binary_erosion(mask, iterations=2)
    
    # Step 3: Extracting the largest connected component to isolate the brain
    labels, num_features = ndi.label(mask)
    if num_features > 0:
        sizes = ndi.sum(mask, labels, range(num_features + 1))
        max_label = np.argmax(sizes[1:]) + 1
        brain_mask = labels == max_label
    else:
        brain_mask = mask
        
    # Step 4: Performing binary dilation (4 iterations) and hole-filling to define final brain mask
    brain_mask = ndi.binary_dilation(brain_mask, iterations=4)
    brain_mask = ndi.binary_fill_holes(brain_mask)
    brain_data = np.where(brain_mask, data, 0)
    
    # 2. Tissue Segmentation (K-Means)
    brain_voxels = brain_data[brain_mask]
    
    if len(brain_voxels) == 0:
        print("Warning: Brain mask empty.")
        return None
        
    X = brain_voxels.reshape(-1, 1)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=5)
    kmeans.fit(X)
    
    centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(centers)
    gm_label = sorted_idx[1] # Middle intensity is GM
    
    gm_voxels = (kmeans.labels_ == gm_label).astype(float)
    gm_map_data = np.zeros_like(data)
    gm_map_data[brain_mask] = gm_voxels
    gm_map_data = ndi.gaussian_filter(gm_map_data, sigma=2)
    
    # 3. Normalization
    output_filename = os.path.basename(raw_t1_path).replace('T1w.nii.gz', 'GM_map.nii')
    output_path = os.path.join(output_dir, output_filename)
    
    gm_img = nib.Nifti1Image(gm_map_data, img.affine)
    mni_template = datasets.load_mni152_template()
    gm_img_normalized = image.resample_to_img(gm_img, mni_template)
    
    nib.save(gm_img_normalized, output_path)
    print(f"Saved: {output_filename}")
    return output_path

def main():
    dataset_dir = os.path.join(os.getcwd(), "data", "ds006148")
    derivatives_dir = os.path.join(dataset_dir, "derivatives")
    
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)
        
    # Find all downloaded T1w images
    # openneuro downloads to structured sub-folders like sub-01/ses-01/anat/...
    search_pattern = os.path.join(dataset_dir, "sub-*", "*", "anat", "*_T1w.nii.gz")
    raw_scans = glob.glob(search_pattern)
    
    # Fallback if flat directory
    if not raw_scans:
        search_pattern = os.path.join(dataset_dir, "sub-*", "*_T1w.nii.gz")
        raw_scans = glob.glob(search_pattern)
        
    print(f"Found {len(raw_scans)} raw T1w scans to process.")
    
    for scan in raw_scans:
        skull_strip_and_segment(scan, derivatives_dir)
        
    print("\nPre-processing completely finished!")

if __name__ == "__main__":
    main()
