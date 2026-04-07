import os
import pandas as pd
from pathlib import Path

def main():
    # 1. Setup paths
    base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_output_dir = base_dir / "data"
    data_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths to source data
    root_dir = base_dir.parent
    aml_data_dir = root_dir / "IBM Transactions for Anti Money Laundering (AML)"
    accounts_csv = aml_data_dir / "LI-Small_accounts.csv"
    trans_csv = aml_data_dir / "LI-Small_Trans.csv"
    
    print(f"Loading accounts from: {accounts_csv}")
    print(f"Loading transactions from: {trans_csv}")
    
    # 2. Data Loading & Cleaning
    df_accounts = pd.read_csv(accounts_csv)
    # Strip whitespace from column names just in case
    df_accounts.columns = df_accounts.columns.str.strip()
    
    # Load transactions. Since it's large, we'll let pandas handle it or read in chunks if memory issues occur.
    # The file is ~650MB which fits in memory on most modern machines.
    df_trans = pd.read_csv(trans_csv)
    df_trans.columns = df_trans.columns.str.strip()
    
    # Handle the duplicate column name 'Account' -> 'Account' and 'Account.1' created by pandas
    # Let's see the actual columns
    cols = df_trans.columns.tolist()
    # It usually loads as 'Account' and 'Account.1'
    rename_mapping = {}
    if 'Account' in cols:
        rename_mapping['Account'] = 'From Account'
    if 'Account.1' in cols:
        rename_mapping['Account.1'] = 'To Account'
        
    df_trans.rename(columns=rename_mapping, inplace=True)
    
    # Verify the columns are correct
    print("Trans columns after rename:", df_trans.columns.tolist())
    
    # 3. Build Edge List
    # Necessary columns
    edge_cols = ['Timestamp', 'From Account', 'To Account', 'Amount Paid', 'Payment Currency', 'Payment Format', 'Is Laundering']
    # Check if all exist, maybe some got stripped differently
    missing_cols = [c for c in edge_cols if c not in df_trans.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in Trans data: {missing_cols}")
        
    df_edges = df_trans[edge_cols].copy()
    
    # Format options for datetime to handle possible mixed formats or speed up
    df_edges['Timestamp'] = pd.to_datetime(df_edges['Timestamp'])
    
    # 4. Build Node List
    # Get all unique accounts from transactions
    from_accs = pd.Series(df_edges['From Account'].dropna().unique(), name='Account Number')
    to_accs = pd.Series(df_edges['To Account'].dropna().unique(), name='Account Number')
    
    all_trans_accs = pd.concat([from_accs, to_accs]).drop_duplicates()
    
    # Create a base dataframe of just Account Numbers from trans
    df_trans_nodes = pd.DataFrame({'Account Number': all_trans_accs})
    
    # Merge with accounts metadata
    # df_accounts has ['Bank Name', 'Bank ID', 'Account Number', 'Entity ID', 'Entity Name']
    # We do an outer join or simply concat and drop duplicates by Account Number, keeping the one with metadata
    
    # Add accounts that appear only in transactions with NaN for other columns
    # We can do this efficiently by appending and dropping duplicates based on 'Account Number'.
    # We keep the 'first' which will be the one from df_accounts (if it exists)
    df_nodes = pd.concat([df_accounts, df_trans_nodes], ignore_index=True)
    df_nodes.drop_duplicates(subset=['Account Number'], keep='first', inplace=True)
    
    # Reset index
    df_nodes.reset_index(drop=True, inplace=True)
    
    print(f"Total Edges: {len(df_edges):,}")
    print(f"Total Nodes: {len(df_nodes):,}")
    
    # 5. Output to Parquet
    nodes_out = data_output_dir / "graph_nodes.parquet"
    edges_out = data_output_dir / "graph_edges.parquet"
    
    print(f"Saving nodes to {nodes_out}...")
    df_nodes.to_parquet(nodes_out, index=False)
    
    print(f"Saving edges to {edges_out}...")
    df_edges.to_parquet(edges_out, index=False)
    
    print("Done!")

if __name__ == "__main__":
    main()
