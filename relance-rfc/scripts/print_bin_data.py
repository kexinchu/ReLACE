import numpy as np
import sys
import os

def print_bin_data(bin_path, num_rows=100, output_file="nohup.out"):
    """Read binary file and print first N rows."""
    
    if not os.path.exists(bin_path):
        print(f"❌ Error: File not found: {bin_path}", file=sys.stderr)
        return False
    
    # Try to load metadata if available
    metadata_path = bin_path + ".metadata.json"
    feature_names = None
    if os.path.exists(metadata_path):
        import json
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
            feature_names = metadata.get('feature_names', None)
            print(f"✅ Loaded feature names from metadata file")
    
    # Read binary file
    with open(bin_path, 'rb') as f:
        n_samples = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        n_features = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
        
        print(f"Binary Feature Cache File: {bin_path}")
        print(f"Total samples: {n_samples}")
        print(f"Total features: {n_features}")
        print(f"Printing first {min(num_rows, n_samples)} rows:")
        print("=" * 100)
        print()
        
        # Read features
        features = np.frombuffer(f.read(n_samples * n_features * 4), dtype=np.float32)
        features = features.reshape(n_samples, n_features)
        
        # Read targets
        targets = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
        
        # Read recalls
        recalls = np.frombuffer(f.read(n_samples * 4), dtype=np.float32)
    
    # Prepare header
    if feature_names:
        header = "Row\t" + "\t".join(feature_names) + "\tTarget(g_q)\tRecall(R_ef)"
    else:
        header = "Row\t" + "\t".join([f"Feature_{i}" for i in range(n_features)]) + "\tTarget(g_q)\tRecall(R_ef)"
    
    # Open output file
    with open(output_file, 'w') as out:
        out.write(header + "\n")
        out.write("-" * 100 + "\n")
        
        num_to_print = min(num_rows, n_samples)
        for i in range(num_to_print):
            row_data = [str(i)]
            for j in range(n_features):
                row_data.append(f"{features[i, j]:.6f}")
            row_data.append(f"{targets[i]:.6f}")
            row_data.append(f"{recalls[i]:.6f}")
            out.write("\t".join(row_data) + "\n")
        
        out.write("\n")
        out.write("=" * 100 + "\n")
        out.write("Summary Statistics:\n")
        out.write(f"  Target (g_q) - Min: {np.min(targets):.6f}, Max: {np.max(targets):.6f}, Mean: {np.mean(targets):.6f}\n")
        out.write(f"  Recall (R_ef) - Min: {np.min(recalls):.6f}, Max: {np.max(recalls):.6f}, Mean: {np.mean(recalls):.6f}\n")
        out.write("\n")
        out.write("Feature Statistics (first 10 features):\n")
        for i in range(min(10, n_features)):
            feat = features[:, i]
            feat_name = feature_names[i] if feature_names and i < len(feature_names) else f"Feature {i}"
            out.write(f"  {feat_name}: Min={np.min(feat):.6f}, Max={np.max(feat):.6f}, Mean={np.mean(feat):.6f}, Std={np.std(feat):.6f}\n")
    
    print(f"✅ Printed {num_to_print} rows to {output_file}")
    return True

def main():
    if len(sys.argv) < 2:
        print("Usage: print_bin_data.py <bin_file_path> [num_rows] [output_file]")
        print("  bin_file_path: Path to binary feature cache file")
        print("  num_rows: Number of rows to print (default: 100)")
        print("  output_file: Output file path (default: nohup.out)")
        sys.exit(1)
    
    bin_path = sys.argv[1]
    num_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    output_file = sys.argv[3] if len(sys.argv) > 3 else "nohup.out"
    
    if not print_bin_data(bin_path, num_rows, output_file):
        sys.exit(1)

if __name__ == '__main__':
    main()

