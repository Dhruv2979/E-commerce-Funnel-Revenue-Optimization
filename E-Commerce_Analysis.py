import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

##DATA PREPARATION
events = pd.read_csv("Events.csv")
sessions = pd.read_csv("Sessions.csv")
users = pd.read_csv("users.csv")
products = pd.read_csv("products.csv")

# Merge csv files
df1 = pd.merge(events, sessions, on="session_id", how="left")
print("After merging  events and session:\n", df1.shape)

df2 = pd.merge(df1, users, on="user_id", how="left")
print("After merging  df1 and users:\n", df2.shape)

df = pd.merge(df2, products, on="product_id", how="left")
print(df)
print("\n")

print("Before:", df.shape)
df = df.drop_duplicates()     #Drop Duplicates
print("After:",df.shape)   
print("\n")

# Null handeling
print("NULL Before Cleaning:\n")
print(df.isnull().sum())
print("\n")

df = df.dropna(subset=["user_id", "event_type", "session_id"])

df["price"] = df["price"].fillna(0)  
df["device"] = df["device"].fillna("unknown")
df["traffic_source"] = df["traffic_source"].fillna("unknown")
df["category"] = df["category"].fillna("unknown")
print("NULL After Cleaning:\n", df.isnull().sum())
print("\n")     

# Create Column for Funnel Stage and Revenue
df["event_type"] = df["event_type"].str.strip().str.lower().str.replace(" ","_")

# Mapping
df["funnel_stage"] = df["event_type"].map({      
    "view":"awareness",
    "add_to_cart":"consideration",
    "purchase":"conversion",
})

print("Check mapping:", df[["event_type", "funnel_stage"]].drop_duplicates())  # Validate

df["revenue"] = df["price"].where(df["event_type"] == "purchase", 0)
print("Total Revenue of Purchase:",df)
print("\n")

##FUNNEL ANALYSIS
# Total users at each stage
stage_user = df.groupby("event_type")["user_id"].nunique()
print("stage Users:",stage_user)
print("\n")

# Conversion Rates
view_to_cart = (stage_user["add_to_cart"]/stage_user["view"]) * 100 
print(f"Conversion Rate of view_to_cart is: {view_to_cart}\n")

cart_to_purchase = (stage_user["purchase"]/stage_user["add_to_cart"]) * 100 
print(f"Conversion Rate of cart_to_purchase is: {cart_to_purchase}\n")

overall = (stage_user["purchase"]/stage_user["view"]) * 100 
print(f"Conversion Rate of overall is:{overall}\n")

# Break down funnel by device and traffic_source
funnel_stage = df.groupby(["device", "traffic_source", "event_type"])["user_id"].nunique().unstack(fill_value=0)

funnel_stage["view_to_cart"] = np.where(funnel_stage["view"] != 0, (funnel_stage["add_to_cart"]/funnel_stage["view"]) * 100, 0)    
funnel_stage["cart_to_purchase"] = np.where(funnel_stage["add_to_cart"] != 0, (funnel_stage["purchase"]/funnel_stage["add_to_cart"]) * 100, 0)
funnel_stage["overall"] = np.where(funnel_stage["view"] != 0, (funnel_stage["purchase"]/funnel_stage["view"]) * 100, 0)
print(f"funnel Stage: {funnel_stage}\n")

##REVENUE ANALYSIS
# Total Revenue
total_revenue = df["revenue"].sum()
print(f"Total revenue is {total_revenue}\n")

# Revenue breakdown by device, traffice_source, category
revenue_device = df.groupby("device")["revenue"].sum().reset_index()
print(f"Revenue by device: {revenue_device}\n")

revenue_trafficeSource = df.groupby("traffic_source")["revenue"].sum().reset_index()
print(f"Revenue by trafficeSource: {revenue_trafficeSource}\n")

revenue_category = df.groupby("category")["revenue"].sum().reset_index()
print(f"Revenue by revenue_category: {revenue_category}\n")

# Top and Bottom performer
# 1)by revenue ["device", "traffic_source"]
revenue_segment = df.groupby(["device", "traffic_source"])["revenue"].sum().reset_index()
top3_revenue = revenue_segment.nlargest(3,"revenue")
bottom3_revenue = revenue_segment.nsmallest(3,"revenue")
print("top 3 segment\n",top3_revenue)
print("bottom 3 segment\n",bottom3_revenue)

# 2)by category
categorys = df.groupby("category")["revenue"].sum().reset_index()
top3_categorys = categorys.nlargest(3,"revenue")
bottom3_categorys = categorys.nsmallest(3,"revenue")
print("top 3 segment\n",top3_categorys)
print("bottom 3 segment\n",bottom3_categorys)

##PROBLEM IDENTIFICATION
# Drop-off Stage
stage_users = df.groupby("event_type")["user_id"].nunique()

view_cart = ((stage_users["view"] - stage_users["add_to_cart"]) / stage_users["view"]) * 100
print(f"drop off from view to cart is: {view_cart}\n")

cart_purchase = ((stage_users["add_to_cart"] - stage_users["purchase"]) / stage_users["add_to_cart"]) * 100
print(f"drop off from cart to purchase is: {cart_purchase}\n")

drop_value_store = {
    "drop_view_cart":view_cart,
    "drop_cart_purchase":cart_purchase
}

max_stage = max(drop_value_store, key=drop_value_store.get)
max_value = drop_value_store[max_stage]
print(f"Highest drop off stage: {max_stage}\n")
print(f"Drop off value: {max_value}\n")

# Worst performing segment
wrost_segment = funnel_stage.sort_values("overall").head(1)
print("wrost segment\n",wrost_segment)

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