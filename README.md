# PythonDataProject
# Seoul Subway and School Data Analysis

## Project Overview

This project analyzes Seoul's subway passenger traffic and its correlation to schools. The aim of the project is to explore subway station crowdedness throughout the day and investigate the closeness of subway stations and schools across Seoul, as well as identify any emerging patterns.
The project uses Python for data cleaning, integration, analysis, and visualization.

## Datasets

The project uses three main datasets:
- **metrodata_translated.csv** - passenger information for all the metro stations in Seoul. Source: https://data.seoul.go.kr/dataList/OA-12252/S/1/datasetView.do
- **school_coordinate_translated.csv** -  information about schools in Seoul, including their coordinates, which district they belong to, school types. Source: https://data.edmgr.kr/dataView.do?id=www-data-go-kr-data-filedata-15152021
- **station_coordinate.csv** -  it documents the metro stations and their locations and coordinates. Source: https://observablehq.com/@taekie/seoul_subway_station_coordinate

## Project Structure

```text
PythonDataProject/
│
├── data/
│   ├── raw/             # Original raw datasets
│   ├── processed/       # Cleaned and normalized datasets
│   └── integrated/      # Combined datasets
│
├── output/              # Generated charts and analysis results
│
├── traffic_commute/     # Traffic and commuting analysis output
│
├── visualization/       # Data visualization
├── visualisations/      # Additional visualizations
│
├── data_cleaning.py     # Data cleaning and normalization
├── data_inspection.py   # Data inspection and validation
├── data_integration.py  # Dataset integration and station matching
├── data_stations_crowdness.py  # Subway crowdedness analysis
├── data_visualization.py      # Subway traffic visualizations
├── nearest-furthest-school.py # School-to-station distance analysis
└── main.py              # Main data processing workflow
```

## Python Libraries Used

- **Pandas** – Data manipulation and cleaning
- **NumPy** – Numerical calculations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualizations

## How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/varian-t/PythonDataProject.git
cd PythonDataProject
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn
```

### 3. Run the project

Run the main processing script:
```bash
python main.py
```

## Contributors

Ojeda Del Moral Cristian (12264781)  
Ha SangMin (12223684)  
Delia Klara (12264783)  
Laeticia Destiny Wijaya (12260022)  
Guirao Cobo Maria (12264647)  
