import argparse
import pandas as pd
import re
import json
import os
import sys

# --- Configuration ---
# Your specific mapping: Int -> String
V_DICT = {
    1: 'C1', 2: 'C2', 3: 'C3', 4: 'C4', 5: 'C5', 6: 'C6', 7: 'C7',
    8: 'T1', 9: 'T2', 10: 'T3', 11: 'T4', 12: 'T5', 13: 'T6', 14: 'T7',
    15: 'T8', 16: 'T9', 17: 'T10', 18: 'T11', 19: 'T12', 20: 'L1',
    21: 'L2', 22: 'L3', 23: 'L4', 24: 'L5', 25: 'L6', 26: 'Sacrum',
    27: 'Cocc', 28: 'T13'
}

# Reverse mapping for CSV parsing: String -> Int (e.g., 'T1' -> 8)
LABEL_TO_INT = {v: k for k, v in V_DICT.items()}


def load_file(file_path):
    """Smart loader for .xlsx and .csv files."""
    ext = os.path.splitext(file_path)[-1].lower()
    try:
        if ext in ['.xlsx', '.xls']:
            # Ensure openpyxl is used for Excel
            return pd.read_excel(file_path, engine='openpyxl')
        else:
            try:
                return pd.read_csv(file_path)
            except UnicodeDecodeError:
                return pd.read_csv(file_path, encoding='latin-1')
    except Exception as e:
        print(f"CRITICAL ERROR loading {file_path}: {e}")
        print("Tip: Make sure the file is not open in Excel.")
        sys.exit(1)


def clean_value(val):
    """Converts CSV values to clean Python types (None, int, float, str)."""
    if pd.isna(val) or val == '':
        return None
    val_str = str(val).strip()

    # Handle common 'empty' markers
    if val_str.lower() in ['x', 'nan', 'n/a']:
        return None

    try:
        f_val = float(val_str)
        if f_val.is_integer():
            return int(f_val)
        return f_val
    except:
        return val_str


def parse_tree_file(tree_path):
    """Maps Subject/Verse IDs to file paths from tree.txt."""
    verse_id_map = {}
    series_map = {}
    folder_pattern = re.compile(r"sub-verse(\d+)(_series(\d+))?")

    if not os.path.exists(tree_path):
        print(f"Error: Tree file not found at {tree_path}")
        sys.exit(1)

    with open(tree_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    current_folder = ""
    for line in lines:
        line = line.strip()
        # 1. Identify Folder
        if "sub-verse" in line and (".json" not in line) and (".nii" not in line):
            clean_name = line.split("---")[-1].strip()
            match = folder_pattern.search(clean_name)
            if match:
                current_folder = clean_name
                subj_id = int(match.group(1))
                series_suffix = match.group(3)

                # Initialize entry
                entry = {'folder': current_folder, 'image': None, 'seg': None}
                if series_suffix:
                    series_map[f"{subj_id}_{series_suffix}"] = entry
                else:
                    verse_id_map[subj_id] = entry

        # 2. Identify Files inside Folder
        elif ".nii.gz" in line:
            filename = line.split(" ")[-1].strip()
            if not current_folder: continue

            match = folder_pattern.search(current_folder)
            if not match: continue

            subj_id = int(match.group(1))
            series_suffix = match.group(3)
            full_path = os.path.join(current_folder, filename)
            is_seg = "_seg.nii.gz" in filename

            if series_suffix:
                key = f"{subj_id}_{series_suffix}"
                if key in series_map:
                    series_map[key]['seg' if is_seg else 'image'] = full_path
            else:
                if subj_id in verse_id_map:
                    verse_id_map[subj_id]['seg' if is_seg else 'image'] = full_path

    return verse_id_map, series_map


def main():
    parser = argparse.ArgumentParser(description="Process VerSe dataset into ML-ready JSONs.")
    parser.add_argument('--tree', required=True, help="Path to tree.txt")
    parser.add_argument('--fracture-data', required=True, help="Path to fracture metadata (.xlsx)")
    parser.add_argument('--demo-data', required=True, help="Path to demographics (.xlsx)")
    parser.add_argument('--output-full', default='verse_full_dataset.json', help="Full dataset output filename")
    parser.add_argument('--output-light', default='verse_fracture_labels.json',
                        help="Light labels-only output filename")

    args = parser.parse_args()

    print("--- 1. Loading Data Files ---")
    verse_map, series_map = parse_tree_file(args.tree)
    df_frac = load_file(args.fracture_data)
    df_demo = load_file(args.demo_data)

    print(f"Loaded {len(df_frac)} fracture entries.")
    print(f"Loaded {len(df_demo)} demographic entries.")

    # --- 2. Build Demographics Lookup ---
    demo_lookup = {}
    demo_cols = df_demo.columns.tolist()
    for _, row in df_demo.iterrows():
        v_id = clean_value(row.iloc[0])  # Assume first col is ID
        if v_id is not None:
            # Capture all extra columns
            data = {col: clean_value(row[col]) for col in demo_cols if col != df_demo.columns[0]}
            demo_lookup[v_id] = data

    full_dataset = []
    light_dataset = []

    # Columns we handle manually (exclude from generic metadata grab)
    processed_cols = ['verse_ID', 'subject_ID', 'dataset', 'CT_image_series', 'age_ct', 'CT_device']
    label_pattern = re.compile(r"^[TL]\d+_fx-[gs]$")  # Matches T1_fx-g, L5_fx-s, etc.

    print("--- 3. Merging and Processing ---")
    for _, row in df_frac.iterrows():
        # Get IDs (handle potential column name variations)
        v_id = clean_value(row.get('verse_ID', row.iloc[0]))
        if v_id is None: continue

        sub_id = clean_value(row.get('subject_ID', v_id))
        split = row.get('dataset', 'unknown')

        # --- Path Resolution ---
        paths = None
        series_info = str(row.get('CT_image_series', ''))

        if v_id in verse_map:
            paths = verse_map[v_id]
        else:
            # Try parsing series info "1 of 2"
            try:
                current_num = int(series_info.split(' ')[0])
                series_idx = current_num - 1
                key = f"{sub_id}_{series_idx}"
                if key in series_map:
                    paths = series_map[key]
            except:
                pass

        if not paths or not paths['image']:
            # Skip if no image found
            continue

        # --- Build Full Entry ---
        entry_full = {
            'verse_id': v_id,
            'subject_id': sub_id,
            'split': split,
            'image_path': paths['image'],
            'seg_path': paths['seg'],
            'scanner': clean_value(row.get('CT_device'))
        }

        # Merge Demographics
        if v_id in demo_lookup:
            entry_full.update(demo_lookup[v_id])

        # Merge other metadata from fracture file
        for col in df_frac.columns:
            if col in processed_cols or label_pattern.match(col): continue
            val = clean_value(row[col])
            if val is not None and col not in entry_full:
                entry_full[col] = val

        if 'age' not in entry_full:
            entry_full['age'] = clean_value(row.get('age_ct'))

        # --- Process Labels with Integer Keys ---
        labels = {}
        # Iterate through our dictionary keys (T1...L6)
        for label_str, label_int in LABEL_TO_INT.items():
            grade_col = f"{label_str}_fx-g"
            shape_col = f"{label_str}_fx-s"

            grade = clean_value(row.get(grade_col))
            shape = clean_value(row.get(shape_col))

            # If we have a grade, add it
            if grade is not None:
                labels[str(label_int)] = {  # JSON keys must be strings, but they represent the int
                    'grade': grade,
                    'shape': shape
                }

        entry_full['labels'] = labels
        full_dataset.append(entry_full)

        # --- Build Light Entry ---
        entry_light = {
            'verse_id': v_id,
            'subject_id': sub_id,
            'split': split,
            'labels': labels
        }
        light_dataset.append(entry_light)

    # --- 4. Saving ---
    print(f"--- 4. Saving Files ---")
    with open(args.output_full, 'w') as f:
        json.dump(full_dataset, f, indent=4)
    print(f"1. Full Dataset: {args.output_full} ({len(full_dataset)} entries)")

    with open(args.output_light, 'w') as f:
        json.dump(light_dataset, f, indent=4)
    print(f"2. Light Labels: {args.output_light} ({len(light_dataset)} entries)")


if __name__ == "__main__":
    main()
