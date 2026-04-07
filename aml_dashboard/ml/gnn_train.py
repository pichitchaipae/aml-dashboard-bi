import os
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import recall_score, confusion_matrix
from pathlib import Path
import numpy as np

class SAGEClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(SAGEClassifier, self).__init__()
        # SAGEConv for Node Embeddings
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        
        # Edge Predictor (predicts if an edge is an anomaly)
        self.lin = torch.nn.Linear(hidden_channels * 2, out_channels)
        
    def encode(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x
        
    def decode(self, z, edge_index):
        src, dst = edge_index[0], edge_index[1]
        z_src = z[src]
        z_dst = z[dst]
        # Concatenate source and destination node embeddings
        z_edge = torch.cat([z_src, z_dst], dim=-1)
        return self.lin(z_edge)

    def forward(self, x, edge_index, decode_edge_index):
        z = self.encode(x, edge_index)
        return self.decode(z, decode_edge_index)


def main():
    base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = base_dir / "data" / "aml_graph_dataset.pt"
    
    print(f"Loading data from {data_path}...")
    data = torch.load(data_path, weights_only=False)
    
    # 2. Feature Initialization
    print("Initializing node features...")
    data.x = torch.ones((data.num_nodes, 1), dtype=torch.float)
    
    # 3. Sub-sampling 100,000 edges
    print("Performing Sub-sampling...")
    num_samples = 100000
    
    pos_idx = (data.y == 1).nonzero(as_tuple=True)[0]
    neg_idx = (data.y == 0).nonzero(as_tuple=True)[0]
    
    num_pos = len(pos_idx)
    take_pos = min(num_pos, num_samples // 2)
    take_neg = num_samples - take_pos
    take_neg = min(len(neg_idx), take_neg) # Safety check
    
    # Randomly select indices
    sampled_pos = pos_idx[torch.randperm(num_pos)[:take_pos]]
    sampled_neg = neg_idx[torch.randperm(len(neg_idx))[:take_neg]]
    
    sampled_idx = torch.cat([sampled_pos, sampled_neg])
    # Shuffle combined array
    sampled_idx = sampled_idx[torch.randperm(len(sampled_idx))]
    
    # Create Prototype Sub-data
    train_edge_index = data.edge_index[:, sampled_idx]
    train_edge_attr = data.edge_attr[sampled_idx]
    train_y = data.y[sampled_idx]
    
    print(f"Sampled {len(train_y)} edges (Pos: {len(sampled_pos)}, Neg: {len(sampled_neg)})")
    
    # 4. Model Architecture & Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SAGEClassifier(in_channels=1, hidden_channels=32, out_channels=1).to(device)
    
    # Move needed tensors to device
    x = data.x.to(device)
    edge_index = train_edge_index.to(device)
    y = train_y.unsqueeze(-1).to(device) # Ensure shape [N, 1] for BCELoss
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    # 5. Training Loop
    epochs = 15
    print(f"Starting Training on {device} for {epochs} epochs...")
    model.train()
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # We pass edge_index for both message passing and evaluation (Prototype logic)
        out = model(x, edge_index, edge_index)
        
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Loss: {loss.item():.4f}")
            
    # 6. Evaluation
    print("Evaluating Model...")
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, edge_index)
        probs = torch.sigmoid(out)
        preds = (probs > 0.5).float().cpu().numpy()
        labels = y.cpu().numpy()
        
        # Calculate Recall and FPR
        # Using sklearn or manual method
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        print("="*40)
        print(f"Prototype Evaluation Results:")
        print(f"Recall: {recall:.4%} (Target >= 85%)")
        print(f"FPR:    {fpr:.4%} (Target <= 20%)")
        print(f"True Pos: {tp}, False Neg: {fn}")
        print(f"False Pos: {fp}, True Neg: {tn}")
        print("="*40)

if __name__ == "__main__":
    main()
