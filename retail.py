import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

# Load Dataset
df = pd.read_csv("Sample_Superstore.csv", encoding="latin1")

# First 5 rows
print("First 5 Rows")
print(df.head())

# Shape
print("\nDataset Shape")
print(df.shape)

# Dataset Info
print("\nDataset Info")
df.info()

# Check Missing Values
print("\nMissing Values")
print(df.isnull().sum())

# Check Duplicate Rows
print("\nDuplicate Rows")
print(df.duplicated().sum())

# Statistical Summary
print("\nStatistical Summary")
print(df.describe())

# Total Sales
total_sales = df["Sales"].sum()

# Total Profit
total_profit = df["Profit"].sum()

# Total Orders
total_orders = df["Order ID"].nunique()

print("\n========== BUSINESS OVERVIEW ==========")
print(f"Total Sales: ${total_sales:,.2f}")
print(f"Total Profit: ${total_profit:,.2f}")
print(f"Total Orders: {total_orders}")


# Sales by Category
category_sales = df.groupby("Category")["Sales"].sum()

print("\nSales by Category:")
print(category_sales)

plt.figure(figsize=(8,5))
category_sales.plot(kind="bar")

plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")

plt.savefig("category_sales.png", dpi=300, bbox_inches="tight")
plt.show()

# Profit by Category
category_profit = df.groupby("Category")["Profit"].sum()

print("\nProfit by Category:")
print(category_profit)

plt.figure(figsize=(8,5))
category_profit.plot(kind="bar")

plt.title("Profit by Category")
plt.xlabel("Category")
plt.ylabel("Total Profit")

plt.savefig("profit_by_category.png", dpi=300, bbox_inches="tight")
plt.show()

# Top 10 States by Sales
top_states = df.groupby("State")["Sales"].sum().sort_values(ascending=False).head(10)

print("\nTop 10 States by Sales:")
print(top_states)

plt.figure(figsize=(10,6))
top_states.plot(kind="bar")

plt.title("Top 10 States by Sales")
plt.xlabel("State")
plt.ylabel("Sales")

plt.savefig("top10_states_sales.png", dpi=300, bbox_inches="tight")
plt.show()

# Top 10 Cities by Sales
top_cities = df.groupby("City")["Sales"].sum().sort_values(ascending=False).head(10)

print("\nTop 10 Cities by Sales:")
print(top_cities)

plt.figure(figsize=(10,6))
top_cities.plot(kind="bar")

plt.title("Top 10 Cities by Sales")
plt.xlabel("City")
plt.ylabel("Sales")

plt.savefig("top10_cities_sales.png", dpi=300, bbox_inches="tight")
plt.show()

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Create Month-Year column
df["Month"] = df["Order Date"].dt.to_period("M")

# Monthly Sales
monthly_sales = df.groupby("Month")["Sales"].sum()

print("\nMonthly Sales:")
print(monthly_sales)

plt.figure(figsize=(12,6))
monthly_sales.plot()

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.savefig("monthly_sales_trend.png", dpi=300, bbox_inches="tight")
plt.show()


# Top 10 Customers by Sales
top_customers = df.groupby("Customer Name")["Sales"].sum().sort_values(ascending=False).head(10)

print("\nTop 10 Customers:")
print(top_customers)

plt.figure(figsize=(12,6))
top_customers.plot(kind="bar")

plt.title("Top 10 Customers by Sales")
plt.xlabel("Customer Name")
plt.ylabel("Sales")

plt.savefig("top10_customers.png", dpi=300, bbox_inches="tight")
plt.show()


# Discount vs Profit
plt.figure(figsize=(8,6))

plt.scatter(df["Discount"], df["Profit"])

plt.title("Discount vs Profit")
plt.xlabel("Discount")
plt.ylabel("Profit")

plt.savefig("discount_vs_profit.png", dpi=300, bbox_inches="tight")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10,8))

sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")

plt.show()


# Features for Prediction
X = df[["Discount", "Profit", "Quantity"]]

# Target Variable
y = df["Sales"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)
print("\nModel Performance")
print("----------------------------")

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches="tight")

plt.show()