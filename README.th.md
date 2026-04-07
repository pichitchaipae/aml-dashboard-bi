[Read in English](README.md)

# AML Decision Support System

เนื่องจากไฟล์ข้อมูลระดับ Enterprise (6.9 ล้านเรคคอร์ด) และไฟล์โมเดลมีขนาดใหญ่มาก โปรเจกต์นี้จึงไม่ได้แนบไฟล์ Data ไว้ใน Repository (ถูก Ignore ไว้) กรุณาทำตามขั้นตอนด้านล่างเพื่อสร้าง Environment และประมวลผลข้อมูลด้วยเครื่องของคุณเอง

### 🚀 คู่มือการติดตั้งและรันโปรเจกต์ (Local Setup & Run Guide)

#### 📋 สิ่งที่ต้องเตรียม (Prerequisites)
- Python 3.9 หรือใหม่กว่า
- พื้นที่ว่างในฮาร์ดดิสก์อย่างน้อย 5-10 GB (สำหรับจัดเก็บ Dataset และไฟล์ Parquet)
- RAM ขั้นต่ำ 16 GB (แนะนำ 32 GB สำหรับการประมวลผล Full-Scale 6.9M Edges)

#### Step 1: ดาวน์โหลด Source Code และตั้งค่า Environment
1. Clone Repository ของโปรเจกต์นี้ลงเครื่อง:
   ```bash
   git clone https://github.com/pichitchaipae/aml-dashboard-bi.git
   cd aml-dashboard-bi
   ```
2. สร้างและเปิดใช้งาน Virtual Environment:
   ```bash
   cd aml_dashboard
   python -m venv .venv
   # สำหรับ Windows:
   .venv\Scripts\activate
   # สำหรับ Mac/Linux:
   source .venv/bin/activate
   ```
3. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   pip install pandas scikit-learn torch torch-geometric pyarrow fastparquet pyvis networkx streamlit pyspark
   ```

#### Step 2: ดาวน์โหลดและเตรียม Dataset (Manual Step)
ข้อมูลต้นฉบับมาจาก IBM สังเคราะห์ขึ้นเพื่อจำลองพฤติกรรมการฟอกเงิน
1. เข้าไปที่ลิงก์ Kaggle: [IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
2. กดดาวน์โหลด Dataset และแตกไฟล์ ZIP
3. นำไฟล์ต่อไปนี้ ไปวางไว้ในโฟลเดอร์ตามโครงสร้าง (หากไม่มีโฟลเดอร์ ให้สร้างใหม่ตามชื่อด้านล่างและตรวจสอบว่ามีไฟล์ `.gitkeep` อยู่):
   - `LI-Small_accounts.csv`
   - `LI-Small_Trans.csv`
   - `LI-Small_Patterns.txt`
   
   *โครงสร้างโฟลเดอร์ควรเป็นดังนี้:*
   ```text
   aml-dashboard-bi/
   ├── IBM Transactions for Anti Money Laundering (AML)/
   │   ├── LI-Small_accounts.csv
   │   ├── LI-Small_Trans.csv
   │   └── LI-Small_Patterns.txt
   └── aml_dashboard/
   ```

#### Step 3: รัน Data Pipeline ตามลำดับ (The Core Engine)
*(ตรวจสอบให้แน่ใจว่าอยู่ในโฟลเดอร์ `aml_dashboard` และ Activate Environment แล้ว)*
เพื่อให้ระบบสร้างโครงข่าย Bipartite Graph และคำนวณ Risk Score ให้รันคำสั่งต่อไปนี้ตามลำดับ (รอให้แต่ละคำสั่งทำงานเสร็จก่อนรันคำสั่งถัดไป):

1. **เตรียมข้อมูลดิบให้เป็น Graph Format (Nodes & Edges):**
   ```bash
   python ml/graph_data_prep.py
   ```
   *(ผลลัพธ์: จะได้ไฟล์ `graph_nodes.parquet` และ `graph_edges.parquet` ในโฟลเดอร์ `data/`)*

2. **สร้าง PyTorch Geometric Dataset:**
   ```bash
   python ml/gnn_dataset.py
   ```
   *(ผลลัพธ์: จะได้ไฟล์ `aml_graph_dataset.pt` สำหรับใช้เทรนโมเดล)*

3. **เทรนโมเดล Graph Neural Network (Optional แต่แนะนำ):**
   ```bash
   python ml/gnn_train.py
   ```
   *(หมายเหตุ: หากต้องการให้ Dashboard แสดงตัวเลขที่แม่นยำ ควรให้โมเดลรันจนครบ Epoch)*

4. **รัน Full-Scale Batch Inference (สร้างตารางแจ้งเตือนจริง 6.9M เรคคอร์ด):**
   ```bash
   python ml/inference.py
   ```
   *(ผลลัพธ์: จะได้ไฟล์ `alert_table.parquet` ซึ่งเป็นหัวใจหลักของ Dashboard)*

5. **สกัด Sub-graph สำหรับทำ Interactive Visualization:**
   ```bash
   python ml/graph_viz.py
   ```
   *(ผลลัพธ์: จะได้ไฟล์ `bipartite_sample.html` ในโฟลเดอร์ `dashboard_assets/`)*

#### Step 4: เปิดใช้งาน Dashboard
เมื่อ Pipeline ทั้งหมดรันเสร็จสมบูรณ์ และมีไฟล์ในโฟลเดอร์ `data/` ครบถ้วน ให้รันคำสั่งนี้เพื่อเปิดหน้า Web Application:
```bash
streamlit run app.py
```
เบราว์เซอร์จะเปิดขึ้นมาอัตโนมัติที่ `http://localhost:8501` พร้อมแสดงผล **AML Decision Support System** ระดับ Enterprise ที่มีข้อมูลจริง 6.9 ล้านเรคคอร์ดของคุณ!
