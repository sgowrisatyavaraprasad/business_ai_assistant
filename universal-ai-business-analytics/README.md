# Universal AI Business Analytics & Sales Prediction System

## 🚀 Step-by-Step Execution Guide

### 1. Prerequisites

Ensure you have Python installed (3.9+ recommended). The application requires the following dependencies:

```bash
# Install all required packages
pip install streamlit pandas numpy scikit-learn plotly statsmodels openpyxl joblib python-dotenv

# Optional: legacy .xls support
pip install xlrd

# Optional: PDF enhancement
pip install reportlab
```

### 2. Verify the Project Structure

Your project directory should look like this:

```
universal-ai-business-analytics/
├── app.py
├── requirements.txt
├── .env
├── data/
│   ├── ecommerce_global.csv
│   ├── retail_chain_sales.csv
│   ├── restaurant_operations.xlsx
│   └── service_revenue_only.csv
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_mapper.py
│   ├── data_cleaner.py
│   ├── financial_analyzer.py
│   ├── sales_analyzer.py
│   ├── feature_engineering.py
│   ├── sales_predictor.py
│   ├── profit_predictor.py
│   ├── chart_generator.py
│   ├── business_insights.py
│   └── report_generator.py
├── database/
│   └── db.py
├── output/
└── utils/
    ├── __init__.py
    └── validators.py
```

### 3. Test Dataset Files

The application comes with 4 sample datasets for testing:

| File | Industry | Description |
|------|----------|-------------|
| `data/ecommerce_global.csv` | E-commerce | Global e-commerce transactions with dates, products, revenue |
| `data/retail_chain_sales.csv` | Retail | Multi-branch retail sales data |
| `data/restaurant_operations.xlsx` | Restaurant | Restaurant operations with multiple sheets |
| `data/service_revenue_only.csv` | Service | Revenue-only data without cost information |

### 4. Run the Application

**Option A: Using Streamlit directly**

```bash
cd universal-ai-business-analytics
streamlit run app.py
```

**Option B: Using the provided launch script (if available)**

```bash
# Check if a launch script exists
ls -la *.sh *.bat 2>/dev/null || echo "No launch scripts found"
```

### 5. Access the Application

Once running, open your web browser and navigate to:

```
http://localhost:8501
```

You should see the Universal AI Business Analytics dashboard.

### 6. Application Navigation

The application features a modern sidebar with these sections:

1. **Home Dashboard** - Overview of KPIs and recent analysis
2. **Upload Dataset** - Upload CSV or Excel files
3. **Data Understanding** - Explore data structure and quality
4. **Data Cleaning** - Clean and prepare data
5. **Financial Analysis** - Calculate financial metrics
6. **Sales Analysis** - Analyze sales patterns and trends
7. **Sales Prediction** - Machine learning sales forecasts
8. **Profit and Loss Prediction** - Future profit forecasting
9. **AI Business Insights** - Rule-based business recommendations
10. **AI Business Chatbot** - Ask questions about your data
11. **Download Reports** - Export analysis reports

### 7. Using the Application

#### Uploading a Dataset

1. Go to **"Upload Dataset"** page
2. Upload CSV or XLSX/XLS files
3. For Excel files, select the desired sheet
4. The system will automatically inspect column names and data types
5. Review the detected column mappings

#### Data Mapping

The system automatically detects these column types:
- **Date**: Date, Order_Date, Transaction_Date, Sales_Date, etc.
- **Product**: Product_Name, Item, Product, etc.
- **Product Category**: Product_Category, Category, etc.
- **Quantity**: Qty, Units_Sold, Quantity, etc.
- **Revenue**: Sales, Total_Sales, Revenue, Sales_Amount, etc.
- **Cost of Goods Sold**: COGS, Product_Cost, Cost, etc.
- **Operating Expenses**: Operating_Expense, Business_Expense, etc.
- **Discount**, **Tax**, **Returns**, **Customer**, **Region**, **Branch**

You can manually correct any incorrect mappings.

#### Financial Analysis

The system calculates:
- Total Revenue
- Total Cost of Goods Sold
- Gross Profit
- Operating Profit
- Profit Margin
- Average Order Value
- Best/Worst selling products
- Loss-making products

#### Sales Prediction

The ML system predicts:
- Next-day, next-7-days, next-30-days sales
- Product-wise forecasts
- Model comparisons (Linear Regression, Random Forest, Gradient Boosting)
- MAE, RMSE, WAPE metrics

#### Chatbot

Ask questions like:
- "What is my total revenue?"
- "How much profit did my company generate?"
- "Which product has the highest sales?"
- "Predict my sales for the next 30 days"
- "Which month performed best?"

### 8. Output and Reports

#### Downloading Reports

Navigate to **"Download Reports"** to export:

- **Financial Analysis Report** (PDF or Excel)
- **Sales Analysis Report** (PDF or Excel)
- **Sales Prediction Report** (PDF or Excel)
- **Profit and Loss Report** (PDF or Excel)
- **Data Quality Report** (PDF or Excel)

All reports include:
- Company/dataset name
- Analysis period
- Actual financial metrics
- Important charts
- Key business insights
- Data limitations

### 9. Troubleshooting

#### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `streamlit run app.py` shows blank page | Ensure you're in the correct directory |
| Charts not loading | Check that data is properly uploaded and mapped |
| Forecasting says "insufficient data" | Minimum 30 data points recommended for reliable predictions |
| Error with Excel files | Ensure `.xlsx` format; `.xls` requires xlrd |
| Chatbot can't find columns | Verify column mappings are correct |

#### If the Application Crashes

1. Check the terminal for error messages
2. Ensure all dependencies are installed
3. Try uploading a different sample dataset
4. Reset the application and try again

#### Resetting State

To clear all analysis state and start fresh:
- Refresh the browser page
- Or clear Streamlit's cache: `streamlit clear`

### 10. Deployment

#### For Production Deployment

```bash
# Install production dependencies only
pip install streamlit pandas numpy scikit-learn plotly statsmodels openpyxl joblib

# Run with production settings
streamlit run app.py --server.headless true --browser.gatherUsageStats false
```

#### Docker Deployment (if needed)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

### 11. Sample Datasets Explained

#### E-commerce Global (`ecommerce_global.csv`)
- Multi-country online retail data
- Contains: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
- Perfect for: Online retail analytics, product performance analysis

#### Retail Chain Sales (`retail_chain_sales.csv`)
- Multi-branch retail operations
- Contains: Date, Product, Category, Quantity, Revenue, Cost, Profit, Branch, City
- Perfect for: Multi-location business analysis, branch comparison

#### Restaurant Operations (`restaurant_operations.xlsx`)
- Multi-sheet Excel file
- Sheets: operations, finances, customers
- Contains: Date, Item, Category, Quantity, Price, Revenue, Cost, Day of week
- Perfect for: Hospitality analytics, multi-sheet Excel support

#### Service Revenue Only (`service_revenue_only.csv`)
- Revenue-only data without costs
- Contains: Date, Client, Service, Revenue, etc.
- Perfect for: Service businesses without product costs, demonstrates handling missing cost data

### 12. Development Notes

#### Adding New Features

1. Create new module in `modules/` directory
2. Follow the existing pattern with proper imports
3. Update `app.py` navigation if adding new pages
4. Add chart functions to `chart_generator.py` if needed
5. Add report generation to `report_generator.py` if needed

#### Extending Column Detection

To add more column alias mappings, edit `modules/data_mapper.py` and update the `ALIASES` dictionary.

#### Customizing Visualizations

Modify chart functions in `modules/chart_generator.py` using Plotly features.

### 13. License

This project is for educational and business analytics purposes.

---

## ✅ Quick Start Commands

```bash
# 1. Navigate to project
cd "C:/Users/Prasad/OneDrive/Desktop/bussiness_ai_assitence/universal-ai-business-analytics"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
streamlit run app.py

# 4. Open http://localhost:8501 in your browser
```

---

**Built with ❤️ using Streamlit, Python, and Machine Learning**