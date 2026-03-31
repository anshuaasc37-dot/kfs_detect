import os

DATASET_PATH = "C:/Users/acer/OneDrive/Desktop/KFS_FINAL/Merged_Dataset"

def remove_bad_files(split):
    label_path = os.path.join(DATASET_PATH, split, "labels")
    image_path = os.path.join(DATASET_PATH, split, "images")

    removed = 0

    print(f"\n Cleaning {split}...")

    for file in os.listdir(label_path):
        if not file.endswith(".txt"):
            continue

        label_file = os.path.join(label_path, file)

        with open(label_file, "r") as f:
            lines = f.readlines()

        delete_file = False

        # Empty file
        if len(lines) == 0:
            delete_file = True

        for line in lines:
            parts = line.strip().split()

            #  Not segmentation (less than 7 values)
            if len(parts) < 7:
                delete_file = True
                break

        if delete_file:
            # remove label
            os.remove(label_file)

            # remove corresponding image
            img_name = file.replace(".txt", ".jpg")  # change if png
            img_file = os.path.join(image_path, img_name)

            if os.path.exists(img_file):
                os.remove(img_file)

            removed += 1

    print(f" Removed {removed} bad files")


# RUN FOR ALL SPLITS
remove_bad_files("train")
remove_bad_files("val")

test_path = os.path.join(DATASET_PATH, "test")
if os.path.exists(test_path):
    remove_bad_files("test")

print("\n Cleaning complete!")