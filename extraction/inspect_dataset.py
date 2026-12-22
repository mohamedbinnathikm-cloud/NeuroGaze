
import zipfile
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

# Project root = NeuroGaze/
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Folder containing the downloaded ZIP files
DATASET_DIR = PROJECT_DIR / "dataset" / "raw"

# Folder where inspection reports will be saved
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. DATASET ZIP FILES
# --------------------------------------------------

ZIP_FILES = [
    "Normal_EyePose.zip",
    "Hypo_EyePose.zip",
    "Hyper_EyePose.zip"
]

# --------------------------------------------------
# 3. INSPECT EACH ZIP FILE
# --------------------------------------------------

for zip_name in ZIP_FILES:

    zip_path = DATASET_DIR / zip_name

    print("\n" + "=" * 65)
    print("DATASET:", zip_name)
    print("=" * 65)

    # Check whether ZIP file exists
    if not zip_path.exists():
        print("ERROR: ZIP file not found!")
        print("Expected location:", zip_path)
        continue

    try:
        with zipfile.ZipFile(zip_path, "r") as zip_file:

            # Get all entries
            files = zip_file.infolist()

            # Separate actual files from directory entries
            actual_files = [
                file for file in files
                if not file.is_dir()
            ]

            print("Total entries:", len(files))
            print("Total actual files:", len(actual_files))

            # Count files by extension
            extensions = {}

            for file in actual_files:
                extension = Path(file.filename).suffix.lower()

                if not extension:
                    extension = "[no extension]"

                extensions[extension] = (
                    extensions.get(extension, 0) + 1
                )

            print("\nFILE TYPES:")

            for extension, count in sorted(extensions.items()):
                print(f"{extension}: {count}")

            # Display first 30 actual files
            print("\nFIRST 30 FILES:")

            for file in actual_files[:30]:
                print(file.filename)

            # Save complete file listing
            report_name = zip_path.stem + "_file_list.txt"
            report_path = OUTPUT_DIR / report_name

            with open(
                report_path,
                "w",
                encoding="utf-8"
            ) as report:

                report.write(f"Dataset: {zip_name}\n")
                report.write(
                    f"Total entries: {len(files)}\n"
                )
                report.write(
                    f"Actual files: {len(actual_files)}\n\n"
                )

                for file in actual_files:
                    report.write(file.filename + "\n")

            print("\nComplete file listing saved to:")
            print(report_path)

    except zipfile.BadZipFile:
        print("ERROR: This ZIP file is corrupted or invalid.")

    except PermissionError:
        print("ERROR: Permission denied while accessing the ZIP.")

    except Exception as error:
        print("ERROR:", error)

print("\n" + "=" * 65)
print("DATASET INSPECTION COMPLETED")
print("=" * 65)
