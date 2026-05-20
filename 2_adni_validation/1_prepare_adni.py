"""
Step 1: ADNI Data Preparation
=============================
Converts raw nested ADNI DICOM files into structured 3D NIfTI files, 
and parses the clinical CSV to generate a participants.tsv file.
"""

import os
import glob
import pandas as pd
import dicom2nifti

def prepare_adni():
    print("--- ADNI DICOM to NIfTI Conversion ---")
    data_dir = os.path.join(os.getcwd(), "data", "ADNI")
    nifti_dir = os.path.join(data_dir, "nifti")
    
    if not os.path.exists(nifti_dir):
        os.makedirs(nifti_dir)
        
    # Find all subject directories (e.g., 002_S_0295)
    # We skip metadata folders or files
    subjects = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and "_S_" in d]
    print(f"Found {len(subjects)} subjects in ADNI folder.")
    
    for sub in subjects:
        sub_dir = os.path.join(data_dir, sub)
        # ADNI nests deep. Find the first directory that actually contains .dcm files
        # A quick way is to find a .dcm file, then get its parent directory
        dcm_files = glob.glob(os.path.join(sub_dir, "**", "*.dcm"), recursive=True)
        
        if not dcm_files:
            print(f"Warning: No DICOM files found for {sub}.")
            continue
            
        # We just take the folder of the first DICOM found to represent this subject's scan
        # (Assuming the user downloaded one primary structural scan per subject as instructed)
        target_dicom_dir = os.path.dirname(dcm_files[0])
        
        output_file = os.path.join(nifti_dir, f"{sub}_T1w.nii.gz")
        
        if os.path.exists(output_file):
            print(f"Skipping {sub}: Already converted.")
            continue
            
        print(f"Converting DICOMs for {sub}...")
        try:
            dicom2nifti.dicom_series_to_nifti(target_dicom_dir, output_file, reorient_nifti=True)
        except Exception as e:
            print(f"Error converting {sub}: {e}")
            
    # Process clinical CSV or XML Metadata
    print("\n--- Generating Clinical participants.tsv ---")
    
    metadata_dir = os.path.join(data_dir, "ADNI-Metadata")
    csv_path = os.path.join(data_dir, "AD-CN_4_27_2026.csv")
    
    records = []
    
    # Check for XML Metadata first
    if os.path.exists(metadata_dir):
        import xml.etree.ElementTree as ET
        xml_files = glob.glob(os.path.join(metadata_dir, "*.xml"))
        for xml_file in xml_files:
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                # The XML has no namespace prefix for the children in <project>, but let's just search by tag
                # Using findall or iter to bypass namespaces if any
                subject_id = None
                group = None
                age = None
                for elem in root.iter():
                    if elem.tag.endswith('subjectIdentifier'):
                        subject_id = elem.text
                    elif elem.tag.endswith('researchGroup'):
                        group = elem.text
                    elif elem.tag.endswith('subjectAge'):
                        age = round(float(elem.text))
                
                if subject_id and group and age:
                    records.append({
                        'participant_id': subject_id,
                        'age': age,
                        'diagnosis': group
                    })
            except Exception as e:
                print(f"Error parsing {xml_file}: {e}")
                
    if records:
        df = pd.DataFrame(records)
        clean_df = df.drop_duplicates(subset=['participant_id'])
        clean_df.to_csv(os.path.join(data_dir, "participants.tsv"), sep='\t', index=False)
        print(f"Successfully generated participants.tsv with {len(clean_df)} subjects from XML metadata!")
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Keep only Subject, Group, and Age. Drop duplicates so 1 row per subject
        clean_df = df[['Subject', 'Age', 'Group']].drop_duplicates(subset=['Subject'])
        
        # Rename to match our pipeline expectations
        clean_df = clean_df.rename(columns={'Subject': 'participant_id', 'Age': 'age', 'Group': 'diagnosis'})
        
        # Save
        clean_df.to_csv(os.path.join(data_dir, "participants.tsv"), sep='\t', index=False)
        print(f"Successfully generated participants.tsv with {len(clean_df)} subjects from CSV!")
    else:
        print(f"Error: No metadata found to generate participants.tsv.")

if __name__ == "__main__":
    prepare_adni()
