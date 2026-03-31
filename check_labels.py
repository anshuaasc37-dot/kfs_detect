import os

# 🔧 CHANGE THIS TO YOUR DATASET ROOT
DATASET_PATH = "C:/Users/acer/OneDrive/Desktop/KFS_FINAL/Merged_Dataset"

def check_labels(split):
    label_path = os.path.join(DATASET_PATH, split, "labels")

    bad_files = []
    empty_files = []
    bad_lines = []

    print(f"\n Checking {split}...")

    for file in os.listdir(label_path):
        if not file.endswith(".txt"):
            continue

        file_path = os.path.join(label_path, file)

        with open(file_path, "r") as f:
            lines = f.readlines()

        #  Empty file
        if len(lines) == 0:
            empty_files.append(file)
            continue

        for i, line in enumerate(lines):
            parts = line.strip().split()

            # Too short (no segmentation)
            if len(parts) < 7:
                bad_files.append(file)
                bad_lines.append((file, i+1, line.strip()))
                continue

            try:
                cls = int(parts[0])

                #  Invalid class
                if cls not in [0, 1]:
                    bad_files.append(file)
                    bad_lines.append((file, i+1, line.strip()))
                    continue

                coords = list(map(float, parts[1:]))

                #  Odd number of coordinates (must be pairs)
                if len(coords) % 2 != 0:
                    bad_files.append(file)
                    bad_lines.append((file, i+1, line.strip()))
                    continue

                #  Not enough polygon points (need at least 3 points = 6 values)
                if len(coords) < 6:
                    bad_files.append(file)
                    bad_lines.append((file, i+1, line.strip()))
                    continue

                #  Values out of range (YOLO format must be 0–1)
                for val in coords:
                    if val < 0 or val > 1:
                        bad_files.append(file)
                        bad_lines.append((file, i+1, line.strip()))
                        break

            except:
                bad_files.append(file)
                bad_lines.append((file, i+1, line.strip()))

    print(f" Bad files: {len(set(bad_files))}")
    print(f" Empty files: {len(empty_files)}")

    print("\n Sample bad entries:")
    for item in bad_lines[:10]:
        print(item)

    return bad_files


# 🔍 RUN CHECK FOR ALL SPLITS
train_bad = check_labels("train")
val_bad = check_labels("val")

# If you have test
test_path = os.path.join(DATASET_PATH, "test")
if os.path.exists(test_path):
    test_bad = check_labels("test")

print("\n Checking completed!")