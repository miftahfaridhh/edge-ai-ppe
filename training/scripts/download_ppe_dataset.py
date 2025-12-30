"""
Download PPE Dataset
=====================
Download PPE detection dataset from Roboflow or other sources.

Usage:
    python training/scripts/download_ppe_dataset.py --source roboflow --output data/datasets/ppe
"""

import argparse
import os
import shutil
from pathlib import Path
import yaml

try:
    from roboflow import Roboflow
    ROBOFLOW_AVAILABLE = True
except ImportError:
    ROBOFLOW_AVAILABLE = False


def download_roboflow(api_key: str, output_dir: str):
    """Download PPE dataset from Roboflow."""
    if not ROBOFLOW_AVAILABLE:
        print("Error: roboflow package not installed. Run: pip install roboflow")
        return False

    if not api_key:
        print("Error: Roboflow API key required. Get it from https://roboflow.com/")
        return False

    try:
        rf = Roboflow(api_key=api_key)

        # PPE Detection Dataset (example - replace with your dataset)
        # This uses a public PPE dataset from Roboflow
        project = rf.workspace("roboflow-universe-projects").project("ppe-detection-uwpx3")
        dataset = project.version(1).download("yolov8", location=output_dir)

        print(f"Dataset downloaded to: {output_dir}")
        return True

    except Exception as e:
        print(f"Error downloading from Roboflow: {e}")
        return False


def create_sample_dataset(output_dir: str):
    """Create a sample dataset structure for testing."""
    output_path = Path(output_dir)

    # Create directories
    for split in ['train', 'val', 'test']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Create dataset.yaml
    dataset_config = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {
            0: 'helmet',
            1: 'no_helmet',
            2: 'vest',
            3: 'no_vest',
            4: 'goggles',
            5: 'mask',
            6: 'gloves',
            7: 'person'
        },
        'nc': 8
    }

    with open(output_path / 'dataset.yaml', 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)

    print(f"Sample dataset structure created at: {output_dir}")
    print("Add your images to:")
    print(f"  - {output_path}/images/train/")
    print(f"  - {output_path}/images/val/")
    print("Add YOLO format labels to:")
    print(f"  - {output_path}/labels/train/")
    print(f"  - {output_path}/labels/val/")

    return True


def download_kaggle(dataset_name: str, output_dir: str):
    """Download dataset from Kaggle."""
    try:
        import kaggle
        kaggle.api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
        print(f"Downloaded from Kaggle to: {output_dir}")
        return True
    except ImportError:
        print("Error: kaggle package not installed. Run: pip install kaggle")
        return False
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download PPE dataset")
    parser.add_argument('--source', choices=['roboflow', 'kaggle', 'sample'],
                       default='sample', help='Dataset source')
    parser.add_argument('--output', '-o', default='data/datasets/ppe',
                       help='Output directory')
    parser.add_argument('--api-key', help='API key for Roboflow/Kaggle')
    parser.add_argument('--dataset', help='Dataset name (for Kaggle)')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.source == 'roboflow':
        api_key = args.api_key or os.environ.get('ROBOFLOW_API_KEY')
        success = download_roboflow(api_key, str(output_dir))

    elif args.source == 'kaggle':
        dataset = args.dataset or 'andrewmvd/hard-hat-detection'
        success = download_kaggle(dataset, str(output_dir))

    else:  # sample
        success = create_sample_dataset(str(output_dir))

    if success:
        print("\n=== Download Complete ===")
        print(f"Dataset location: {output_dir}")
        print("\nNext steps:")
        print("1. Verify dataset structure")
        print("2. Run training: ./scripts/train.sh")
    else:
        print("\n=== Download Failed ===")
        print("Try alternative sources or collect your own data")


if __name__ == '__main__':
    main()
