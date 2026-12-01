import torch
import kagglehub

path = kagglehub.dataset_download(
    "hojjatk/mnist-dataset",
    output_dir="./mnist"
)

print("Path to dataset files:", path)