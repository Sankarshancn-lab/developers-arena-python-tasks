\# Week 3: Introduction to Data Analysis



\## Project: Sales Data Analysis



This project was completed as part of the Developers Arena Python Internship — Week 3.



The project focuses on analysing a real sales dataset using Python and Pandas to identify sales trends, product performance, regional revenue, and important business metrics.



\## Objectives



\* Understand and explore a real-world CSV dataset.

\* Load and analyse data using Pandas.

\* Identify missing values and duplicate records.

\* Perform data cleaning and preprocessing.

\* Calculate key sales metrics.

\* Generate meaningful business insights.



\## Project Structure



```text

week-03/

│

├── sales\_analysis.py

├── sales\_data.csv

├── cleaned\_sales\_data.csv

├── analysis\_report.md

├── requirements.txt

└── README.md

```



\## Dataset Information



The dataset contains 100 sales transactions and the following columns:



\* Date

\* Product

\* Quantity

\* Price

\* Customer\_ID

\* Region

\* Total\_Sales



\## Technologies Used



\* Python

\* Pandas

\* CSV

\* Git and GitHub



\## Installation



Install the required dependency:



```bash

pip install -r requirements.txt

```



\## How to Run



Navigate to the week-03 directory:



```bash

cd week-03

```



Run the analysis:



```bash

python sales\_analysis.py

```



\## Analysis Performed



1\. Loaded the sales dataset using Pandas.

2\. Explored dataset dimensions, columns, data types, and statistical summaries.

3\. Checked missing values and duplicate records.

4\. Converted date values into datetime format.

5\. Validated numeric data and recalculated total sales.

6\. Calculated total revenue and units sold.

7\. Identified the best-selling product.

8\. Analysed product-wise and region-wise revenue.

9\. Performed monthly sales analysis.

10\. Generated a cleaned CSV file and a detailed analysis report.



\## Key Results



| Metric                    |      Result |

| ------------------------- | ----------: |

| Total Revenue             | ₹12,365,048 |

| Total Units Sold          |         478 |

| Average Transaction Value | ₹123,650.48 |

| Best-Selling Product      |      Laptop |

| Highest Revenue Region    |       North |

| Best Sales Month          |  March 2024 |



\## Output Files



\* `cleaned\_sales\_data.csv` — Contains the cleaned dataset.

\* `analysis\_report.md` — Contains the detailed analysis and business insights.



\## Conclusion



This project provided practical experience in analysing real-world data using Pandas. It demonstrated data exploration, validation, cleaning, aggregation, statistical analysis, and the interpretation of business insights.



