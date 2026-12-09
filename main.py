import glob
import os
import sys
import ZSSR
import os.path
import configs

if len(sys.argv) > 1:
    DATASET_NAME = sys.argv[1]
else:
    DATASET_NAME = "fern"
    print("Usage: python script.py <dataset_name>")
    print(f"Using default dataset: {DATASET_NAME}")

conf = configs.Config(DATASET_NAME)

os.makedirs(conf.result_path, exist_ok=True)
print(f"Results will be saved to: {conf.result_path}")

image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.tif', '*.webp']
files = []
for ext in image_extensions:
    files.extend(glob.glob(f'{conf.sparse_images}/{ext}'))
    files.extend(glob.glob(f'{conf.sparse_images}/{ext.upper()}'))
files = sorted(files)

print(f"Found {len(files)} image files in {conf.sparse_images}")
if files:
    print("File extensions found:", list(set([os.path.splitext(f)[1].lower() for f in files])))
else:
    print("No image files found!")

depth_dir = conf.depth_dir

for file_ind, input_file in enumerate(files):
    
    filename = os.path.basename(input_file)
    output_filepath = os.path.join(conf.result_path, filename)
    
    if os.path.exists(output_filepath):
        print(f"Skipping [{file_ind + 1}/{len(files)}] {filename}, result already exists.")
        continue

    print(f"Processing [{file_ind + 1}/{len(files)}] {filename}...")
    
    basename = os.path.splitext(filename)[0]
    
    if basename.startswith('image'):
        idx = basename.replace('image', '')
    else:
        idx = basename
    
    if depth_dir:
        net = ZSSR.ZSSR(input_file, depth_dir=depth_dir, conf=conf, kernels=None)
    else:
        net = ZSSR.ZSSR(input_file, depth_dir=None, conf=conf, kernels=None)
    
    net.run()