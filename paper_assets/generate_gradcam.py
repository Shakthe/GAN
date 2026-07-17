import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch.nn.functional as F
import os
import random

# We must use CPU. Apple MPS does not fully support PyTorch backward hooks yet.
device = torch.device("cpu")
# Load the raw PyTorch model from the Ultralytics wrapper
model = YOLO("../runs/classify/student_attention/hho_optimized_run/weights/best.pt").model.to(device)
model.eval()

# --- THE FIX: Force PyTorch to track gradients for XAI ---
for param in model.parameters():
    param.requires_grad = True

# Grab a random focused image
img_dir = "../yolo_workspace/yolo_dataset/val/focused"
img_name = random.choice([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
img_path = os.path.join(img_dir, img_name)

# Prepare image
orig_img = cv2.imread(img_path)
orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(orig_img, (128, 128))
img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
img_tensor = img_tensor.to(device)

# --- THE FIX: Force the input tensor to track gradients too ---
img_tensor.requires_grad_(True)

# Grad-CAM Hooks
activations = None
gradients = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_in, grad_out):
    global gradients
    gradients = grad_out[0]

# Attach hooks to the final C2f bottleneck block in YOLOv8-cls (Layer 8)
target_layer = model.model[8]
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# Forward pass
output = model(img_tensor)

# Handle the tuple output from the PyTorch model
if isinstance(output, tuple):
    logits = output[0]  # Extract the actual prediction tensor
else:
    logits = output

target_class = logits.argmax(dim=1).item()

# Backward pass
model.zero_grad()
class_loss = logits[0, target_class]
class_loss.backward()

# Calculate Grad-CAM
weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
cam = torch.sum(weights * activations, dim=1).squeeze()
cam = F.relu(cam) # Only positive influences
cam = cam.detach().cpu().numpy()

# Normalize and resize
cam = cv2.resize(cam, (orig_img.shape[1], orig_img.shape[0]))
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
cam_uint8 = np.uint8(255 * cam)

# Apply Colormap
heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
overlay = cv2.addWeighted(orig_img, 0.5, heatmap, 0.5, 0)

# Plotting (Springer-Compliant Formatting)
fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor='white')
axes[0].imshow(orig_img)
axes[0].set_title("Original Input", fontsize=14, fontweight='bold')
axes[0].axis('off')

axes[1].imshow(overlay)
axes[1].set_title("Grad-CAM Heatmap", fontsize=14, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
output_filename = "5_gradcam_analysis.jpg"
plt.savefig(output_filename, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Saved perfectly formatted Grad-CAM to {output_filename}")