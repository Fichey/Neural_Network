import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import csv

# 1. Load the dataset
file_path = './regression/steps-large-training.csv'
if not os.path.exists(file_path):
    print(f"Error: Could not find {file_path}. Please check the path.")
    exit()

parsed_data = []
with open(file_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader) 
    
    for row in reader:
        parsed_data.append([float(row[0]), float(row[1]), float(row[2])])

data = np.array(parsed_data)

# Fix the shape issue we discussed earlier!
x_train_np = data[:, 1].reshape(-1, 1) 
y_train_np = data[:, 2].reshape(-1, 1)

# ==========================================
# NEW: MIN-MAX NORMALIZATION
# ==========================================
x_min, x_max = x_train_np.min(), x_train_np.max()
y_min, y_max = y_train_np.min(), y_train_np.max()

print("="*40)
print("COPY THESE CONSTANTS TO YOUR IPYNB FILE:")
print(f"X_MIN = {x_min}")
print(f"X_MAX = {x_max}")
print(f"Y_MIN = {y_min}")
print(f"Y_MAX = {y_max}")
print("="*40)

# Scale the data to be between 0 and 1
x_train_norm_np = (x_train_np - x_min) / (x_max - x_min)
y_train_norm_np = (y_train_np - y_min) / (y_max - y_min)

x_train = torch.tensor(x_train_norm_np, dtype=torch.float32)
y_train = torch.tensor(y_train_norm_np, dtype=torch.float32)
# ==========================================


def train_and_export(name, layers_config, x, y, export_file):
    print(f"\nTraining {name}...")
    
    # Build PyTorch Model
    modules = []
    input_dim = 1
    for h_dim in layers_config:
        modules.append(nn.Linear(input_dim, h_dim))
        modules.append(nn.Sigmoid())
        input_dim = h_dim
    modules.append(nn.Linear(input_dim, 1))
    
    model = nn.Sequential(*modules)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train
    epochs = 30000
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 1000 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], MSE Loss: {loss.item():.6f}")

    # Format weights and write them to the Python file
    export_file.write(f"\n# === {name} Weights ===\n")
    
    def format_arr(tensor, transpose=False):
        arr = tensor.detach().numpy()
        if transpose:
            arr = arr.T
        
        # CHANGED HERE: We convert to a pure list and string-format the dtype directly
        return f"np.array({arr.tolist()}, dtype=np.float32)"

    linear_layer_idx = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            w_str = format_arr(m.weight, transpose=True)
            b_str = format_arr(m.bias.unsqueeze(1))
            
            export_file.write(f"{name}_w{linear_layer_idx} = {w_str}\n")
            export_file.write(f"{name}_b{linear_layer_idx} = {b_str}\n")
            linear_layer_idx += 1

# Open a new file to store the weights
export_filename = "exported_weights_steps.py"
with open(export_filename, "w", encoding="utf-8") as f:
    f.write("import numpy as np\n")
    
    train_and_export("model1", [5], x_train, y_train, f)          
    train_and_export("model2", [10], x_train, y_train, f)         
    train_and_export("model3", [5, 5], x_train, y_train, f)       

print(f"\nSuccess! All weights have been saved to '{export_filename}'.")