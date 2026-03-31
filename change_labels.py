import os

BASE_PATH = "C:/Users/acer/OneDrive/Desktop/KFS_FINAL/Merged_Dataset"

TRAIN_LABELS = os.path.join(BASE_PATH, "train/labels")
VAL_LABELS   = os.path.join(BASE_PATH, "val/labels")
TEST_LABELS  = os.path.join(BASE_PATH, "test/labels")

def fix_labels(folder):
    for file in os.listdir(folder):
        if not file.endswith(".txt"):
            continue

        file_path = os.path.join(folder, file)

        with open(file_path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()

            if len(parts) == 0:
                continue

            cls = int(parts[0])

            #    NEW FIX
            if cls == 0:
                new_cls = 0   # FAKE
            elif cls == 2 or cls == 1:
                new_cls = 1   # REAL
            else:
                continue  # ignore truly unknown

            parts[0] = str(new_cls)
            new_lines.append(" ".join(parts))

        # Only overwrite if something exists
        if new_lines:
            with open(file_path, "w") as f:
                f.write("\n".join(new_lines))

# Run
fix_labels(TRAIN_LABELS)
fix_labels(VAL_LABELS)
fix_labels(TEST_LABELS)

print(" Labels fixed safely (0=FAKE, 1=REAL)")