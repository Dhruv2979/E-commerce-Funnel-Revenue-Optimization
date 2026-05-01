import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

##DATA PREPARATION
events = pd.read_csv(r"C:\Users\DHRUV SHAH\E-commerce Funnel And Revenue\Events.csv")
sessions = pd.read_csv(r"C:\Users\DHRUV SHAH\E-commerce Funnel And Revenue\Sessions.csv")
users = pd.read_csv(r"C:\Users\DHRUV SHAH\E-commerce Funnel And Revenue\users.csv")
products = pd.read_csv(r"C:\Users\DHRUV SHAH\E-commerce Funnel And Revenue\products.csv")

# Merge csv files
df1 = pd.merge(events, sessions, on="session_id", how="left")
df2 = pd.merge(df1, users, on="user_id", how="left")
df = pd.merge(df2, products, on="product_id", how="left")
print(df)

print(df.drop_duplicates())   #Drop Duplicates
print("\n")
print(df.isnull())            #check NULL values
print(df.isnull().sum())      #Sum of NULL values 

# Create Column for Funnel Stage and Revenue
df["funnel_stage"] = df["event_type"].map({
    "view":"awareness",
    "add to cart":"consideration",
    "purchase":"conversion",
})

df["revenue"] = df["price"].where(df["event_type"] == "purchase", 0)
print(df)
print("\n")

##FUNNEL ANALYSIS
# Total users at each stage
stage_user = df.groupby("event_type")["user_id"].nunique()
print(stage_user)
print("\n")

# Conversion Rates
view_to_cart = stage_user["add_to_cart"]/stage_user["view"] 
print(view_to_cart)
print("\n")  
cart_to_purchase = stage_user["purchase"]/stage_user["add_to_cart"]
print(cart_to_purchase)
print("\n")
overall = stage_user["purchase"]/stage_user["view"]
print(overall)
print("\n")

# Break down funnel by device and traffic_source
funnel_stage = df.groupby(["device", "traffic_source", "event_type"])["user_id"].nunique().unstack(fill_value=0)

funnel_stage["view_to_cart"] = stage_user["add_to_cart"]/stage_user["view"]      
funnel_stage["cart_to_purchase"] = stage_user["purchase"]/stage_user["add_to_cart"]
funnel_stage["overall"] = stage_user["purchase"]/stage_user["view"]
print(funnel_stage)
print("\n")

##REVENUE ANALYSIS
# Total Revenue
print(f"Total revenue is {df["revenue"].sum()}")
print("\n")

# Revenue breakdown by device, traffice_source, category
revenue_device = df.groupby("device")["revenue"].sum().reset_index()
print(revenue_device)
print("\n")
revenue_trafficeSource = df.groupby("traffic_source")["revenue"].sum().reset_index()
print(revenue_trafficeSource)
print("\n")
revenue_category = df.groupby("category")["revenue"].sum().reset_index()
print(revenue_category)
print("\n")

# Top and Bottom performer
# 1)by revenue ["device", "traffic_source"]
revenue_segment = df.groupby(["device", "traffic_source"])["revenue"].sum().reset_index()
top3_revenue = revenue_segment.nlargest(3,"revenue")
bottom3_revenue = revenue_segment.nsmallest(3,"revenue")
print(top3_revenue)
print(bottom3_revenue)
print("\n")

# 2)by category
categorys = df.groupby("category")["revenue"].sum().reset_index()
top3_categorys = categorys.nlargest(3,"revenue")
bottom3_categorys = categorys.nsmallest(3,"revenue")
print(top3_categorys)
print(bottom3_categorys)
print("\n")

##PROBLEM IDENTIFICATION
# Drop-off Stage
stage_users = df.groupby("event_type")["user_id"].nunique()

drop_view_cart = (stage_users["view"] - stage_users["add_to_cart"]) / stage_users["view"]
print(drop_view_cart)
print("\n")
drop_cart_purchase = (stage_users["add_to_cart"] - stage_users["purchase"]) / stage_users["add_to_cart"]
print(drop_cart_purchase)
print("\n")

# Worst performing segment
wrost_segment = funnel_stage.sort_values("overall").head(1)
print(wrost_segment)
print("\n")

##Visualization
# 1)funnel chart
stage_user = df.groupby("event_type")["user_id"].nunique().reset_index()
sns.barplot(x="event_type", y="user_id", data=stage_user)
plt.title("Funnel Stages")
plt.xlabel("Event type")
plt.ylabel("Users")
plt.show()

# 2)conversion comparison
funnel_reset = funnel_stage.reset_index()
sns.barplot(x="device", y="overall", hue="traffic_source", data=funnel_reset)
plt.title("conversion comparison")
plt.show()

# 3)Revenue breakdown chart
sns.barplot(x="device", y="revenue", data=revenue_device)
plt.title("Revenue By device")
plt.show()

sns.barplot(x="traffic_source", y="revenue", data=revenue_trafficeSource)
plt.title("Revenue By Traffic Source")
plt.show()

sns.barplot(x="category", y="revenue", data=revenue_category)
plt.title("Revenue By Category")
plt.show()