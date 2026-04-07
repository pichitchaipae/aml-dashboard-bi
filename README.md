[อ่านภาษาไทย](README.th.md)

# AML Decision Support System

Due to the massive size of the enterprise-level dataset (6.9 million records) and model files, data files are not included in this repository (they are ignored via `.gitignore`). Please follow the steps below to set up your environment and process the data locally.

### 🚀 Local Setup & Run Guide

#### 📋 Prerequisites
- Python 3.9 or newer
- At least 5-10 GB of free disk space (for dataset and Parquet files)
- Minimum 16 GB RAM (32 GB recommended for full-scale processing of 6.9M edges)

#### Step 1: Download Source Code and Setup Environment
1. Clone the repository to your local machine:
   ```bash
   git clone https://github.com/pichitchaipae/aml-dashboard-bi.git
   cd aml-dashboard-bi
   ```
2. Create and activate a Virtual Environment:
   ```bash
   cd aml_dashboard
   python -m venv .venv
   # For Windows:
   .venv\Scripts\activate
   # For Mac/Linux:
   source .venv/bin/activate
   ```
3. Install required dependencies:
   ```bash
   pip install pandas scikit-learn torch torch-geometric pyarrow fastparquet pyvis networkx streamlit pyspark
   ```

#### Step 2: Download and Prepare Dataset (Manual Step)
The dataset is synthesized by IBM to simulate money laundering behaviors.
1. Go to the Kaggle link: [IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
2. Download the dataset and extract the ZIP file.
3. Place the following files in the structured directories (if the folder doesn't exist, create it as shown below and ensure the `.gitkeep` file is present):
   - `LI-Small_accounts.csv`
   - `LI-Small_Trans.csv`
   - `LI-Small_Patterns.txt`
   
   *Directory structure should look like this:*
   ```text
   aml-dashboard-bi/
   ├── IBM Transactions for Anti Money Laundering (AML)/
   │   ├── LI-Small_accounts.csv
   │   ├── LI-Small_Trans.csv
   │   └── LI-Small_Patterns.txt
   └── aml_dashboard/
   ```

#### Step 3: Run Data Pipeline Sequentially (The Core Engine)
*(Ensure you are in the `aml_dashboard` directory and the virtual environment is activated)*
Execute the following scripts in order to build the bipartite graph and compute risk scores. Wait for each script to finish before running the next one:

1. **Prepare raw data into Graph format (Nodes & Edges):**
   ```bash
   python ml/graph_data_prep.py
   ```
   *(Output: `graph_nodes.parquet` and `graph_edges.parquet` in the `data/` directory)*

2. **Create PyTorch Geometric Dataset:**
   ```bash
   python ml/gnn_dataset.py
   ```
   *(Output: `aml_graph_dataset.pt` used for model training)*

3. **Train Graph Neural Network Model (Optional but recommended):**
   ```bash
   python ml/gnn_train.py
   ```
   *(Note: To display accurate figures on the dashboard, it is recommended to let the model train for the full number of epochs)*

4. **Run Full-Scale Batch Inference (Generate actual alerts table for 6.9M records):**
   ```bash
   python ml/inference.py
   ```
   *(Output: `alert_table.parquet`, which acts as the main engine for the Dashboard)*

5. **Extract Sub-graph for Interactive Visualization:**
   ```bash
   python ml/graph_viz.py
   ```
   *(Output: `bipartite_sample.html` in the `dashboard_assets/` directory)*

#### Step 4: Run the Dashboard
Once the entire pipeline is complete and all files are available in the `data/` directory, run this command to start the web application:
```bash
streamlit run app.py
```
Your browser will automatically open `http://localhost:8501`, presenting the Enterprise-level **AML Decision Support System** powered by your local 6.9 million records data!
