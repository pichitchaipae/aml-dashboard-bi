import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import gc
from pathlib import Path
from gnn_train import SAGEClassifier

def main():
    base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = base_dir / "data" / "aml_graph_dataset.pt"
    out_path = base_dir / "data" / "alert_table.parquet"
    
    print(f"Loading FULL dataset from {data_path}...")
    data = torch.load(data_path, weights_only=False)
    
    # 2. Feature Initialization
    print("Initializing features...")
    data.x = torch.ones((data.num_nodes, 1), dtype=torch.float)
    
    # 4. Model Setup (Random Weights Prototype)
    model = SAGEClassifier(in_channels=1, hidden_channels=32, out_channels=1)
    model.eval()
    
    # 5. Full Batch Inference
    print("Step 1: Generating Node Embeddings via GNN (Full Graph Message Passing)...")
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index)
        
    print("Step 2: Starting Batch Edge Prediction...")
    batch_size = 500000
    num_edges = data.edge_index.size(1)
    all_probs = []
    
    num_batches = (num_edges + batch_size - 1) // batch_size
    
    # We only need the edge_index and decode step now.
    with torch.no_grad():
        for b, i in enumerate(range(0, num_edges, batch_size)):
            print(f"Processing batch {b+1}/{num_batches} (Edges {i} to {min(i+batch_size, num_edges)})...")
            batch_edge_index = data.edge_index[:, i:i+batch_size]
            
            # Predict
            out = model.decode(z, batch_edge_index)
            probs = torch.sigmoid(out).squeeze().numpy()
            
            all_probs.append(probs)
            
            # Free memory
            del batch_edge_index
            del out
            del probs
            gc.collect()

    print("Step 3: Combining Data and Saving to Parquet...")
    final_probs = np.concatenate(all_probs)
    
    src = data.edge_index[0].numpy()
    dst = data.edge_index[1].numpy()
    labels = data.y.numpy()
    
    df_alert = pd.DataFrame({
        'From Account': src,
        'To Account': dst,
        'Risk Score': final_probs,
        'Is Laundering': labels
    })
    
    # Clean up massive objects before pandas export
    del data
    del z
    del all_probs
    gc.collect()
    
    print(f"Saving {len(df_alert)} FULL edges to {out_path}...")
    df_alert.to_parquet(out_path, index=False)
    print("Done! Real-Time Dashboard should now reflect 6.9M edges.")

if __name__ == "__main__":
    main()
