# Care Transition Efficiency & Placement Outcome Analytics

## Project Overview

The **Care Transition Efficiency & Placement Outcome Analytics** project focuses on analysing data related to the Unaccompanied Alien Children (UAC) Program.

The main objective is to understand the movement of children through different stages, from intake and custody to care and discharge, using data analysis and visualization.

## Objectives

- Analyse CBP intake and transfer trends.
- Understand HHS discharge patterns.
- Monitor active backlog and pipeline movement.
- Evaluate transfer efficiency and discharge effectiveness.
- Identify monthly trends and operational patterns.
- Present important findings through an interactive dashboard.

## Technologies Used

- **Python** – Programming and data analysis
- **Pandas** – Data cleaning and manipulation
- **NumPy** – Numerical operations
- **Plotly** – Interactive charts and visualizations
- **Streamlit** – Interactive dashboard development

## Project Structure

```text
UAC-Care-Transition-Analytics/
│
├── app.py
├── metrics.py
├── requirements.txt
│
├── Cleaned_Data/
│   └── cleaned_uac_data.csv
│
├── Monthly_UA/
│   └── monthly_uac_analysis.csv
│
├── README.md
└── .gitignore
```

## Key Features

- Data cleaning and preprocessing
- Missing-value and duplicate checks
- Date and numerical data conversion
- Monthly trend analysis
- Intake, transfer and discharge analysis
- Backlog monitoring
- Transfer efficiency analysis
- Discharge effectiveness analysis
- Interactive charts and tables
- Date-based filtering
- CSV data export

## Dashboard

The project includes an interactive dashboard developed using Streamlit to present key performance indicators, trends and analytical findings.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/deonahub/UAC-Care-Transition-Analytics.git
```

### 2. Navigate to the project folder

```bash
cd UAC-Care-Transition-Analytics
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app.py
```

## Learning Outcomes

Through this project, I gained practical experience in:

- Working with real-world datasets
- Data cleaning and preprocessing
- Exploratory data analysis
- Data visualization
- Python programming
- Building interactive dashboards using Streamlit

## Author

**Deona Rego**

Data Science Intern – Unified Mentor
