import torch
import os

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

IMAGE_SIZE = 128
CHANNELS_IMG = 3
Z_DIM = 256

FEATURES_CRITIC = 48
FEATURES_GEN = 48

BATCH_SIZE = 64
NUM_WORKERS = 0
CRITIC_ITERATIONS = 1

EPOCHS = 60

# TTUR: critic gets higher LR than generator
CRITIC_LR = 0.0002
GEN_LR = 0.0001
BETA1 = 0.0
BETA2 = 0.9

DATASET_PATH = "../images"
WORKSPACE_DIR = "outputs"

CHECKPOINT_FILE = os.path.join(WORKSPACE_DIR, "wgan_mac_checkpoint.pth")
FINAL_GENERATOR_PATH = "final_generator.pth"
