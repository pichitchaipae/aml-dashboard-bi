import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from pathlib import Path

def main():
    # 1. Setup
    base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = base_dir / "data"
    nodes_path = data_dir / "graph_nodes.parquet"
    edges_path = data_dir / "graph_edges.parquet"
    output_path = data_dir / "aml_graph_dataset.pt"

    print(f"Loading nodes from {nodes_path}...")
    df_nodes = pd.read_parquet(nodes_path)
    
    print(f"Loading edges from {edges_path}...")
    df_edges = pd.read_parquet(edges_path)
    
    # Check if necessary columns exist
    if 'Account Number' not in df_nodes.columns:
        raise ValueError(f"Expected 'Account Number' in nodes, found: {df_nodes.columns}")
        
    required_edge_cols = ['From Account', 'To Account', 'Amount Paid', 'Is Laundering']
    for col in required_edge_cols:
        if col not in df_edges.columns:
            raise ValueError(f"Expected '{col}' in edges, found: {df_edges.columns}")

    # 2. Node Mapping
    print("Mapping nodes to continuous indices...")
    # Create mapping from Account Number (string) to an Integer
    unique_accounts = df_nodes['Account Number'].values
    account_to_id = {acc: i for i, acc in enumerate(unique_accounts)}
    
    # 3. Process Edges to conserve memory
    print("Processing edge indices...")
    # Map From and To accounts to integer IDs
    # Drop rows with unmapped accounts just in case, though from previous step they should all exist
    df_edges['src'] = df_edges['From Account'].map(account_to_id)
    df_edges['dst'] = df_edges['To Account'].map(account_to_id)
    
    # Drop NAs if any mapping failed (safety check to avoid float indexing)
    df_edges.dropna(subset=['src', 'dst'], inplace=True)
    
    # Create Edge Index: shape [2, num_edges]
    src = torch.tensor(df_edges['src'].values, dtype=torch.long)
    dst = torch.tensor(df_edges['dst'].values, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)
    
    print("Normalizing edge attributes...")
    # 4. Edge Attributes (Amount Paid)
    amounts = df_edges['Amount Paid'].values.astype(np.float32)
    # Simple Standardization
    mean_val = np.mean(amounts)
    std_val = np.std(amounts)
    if std_val > 0:
        amounts_normalized = (amounts - mean_val) / std_val
    else:
        amounts_normalized = amounts - mean_val
        
    edge_attr = torch.tensor(amounts_normalized, dtype=torch.float).view(-1, 1)
    
    # 5. Labels (y validation)
    print("Processing labels...")
    labels = df_edges['Is Laundering'].values.astype(np.float32)
    y = torch.tensor(labels, dtype=torch.float)
    
    # We are modeling this as an edge classification task based on the dataset nature,
    # or a node classification task if we were predicting illicit accounts.
    # Since 'Is Laundering' is on the transactions, this is an Edge Classification or Link Prediction graph.
    
    # To save memory, delete large dataframes before creating the Data object
    num_nodes = len(unique_accounts)
    del df_nodes
    del df_edges
    del src, dst
    
    # Create PyG Data object
    print("Constructing PyTorch Geometric Data object...")
    data = Data(
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        num_nodes=num_nodes
    )
    
    print(f"Graph Data Summary:\n{data}")
    print(f"Edge Index shape: {data.edge_index.shape}")
    print(f"Edge Attr shape: {data.edge_attr.shape}")
    print(f"Labels shape: {data.y.shape}")
    
    # 6. Save Data
    print(f"Saving graph dataset to {output_path}...")
    torch.save(data, output_path)
    print("Done!")

if __name__ == '__main__':
    main()
