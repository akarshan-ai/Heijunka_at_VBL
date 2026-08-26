import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import pulp

# --- CONFIGURATION ---
st.set_page_config(page_title="Optimal BatchSize Predictor", layout="wide")
st.title("Optimal BatchSize Predictor")
st.markdown("---")


Z_VALUES = {"90%": 1.28, "95%": 1.65, "99%": 2.33}


forecast_results = pd.read_excel("VBl_PepsiCo_df.xlsx")
forecast_results['ds'] = pd.to_datetime(forecast_results['ds'])
forecast_results['Expiry_Date'] = pd.to_datetime(forecast_results['Expiry_Date'])

import pandas as pd

def greedy_logic(demand_dict, matrix):
    dd = []
    

    demand_df = pd.DataFrame(list(demand_dict.items()), columns=['SKU', 'Forecasted Demand'])
    

    top_sku = demand_df.loc[demand_df['Forecasted Demand'].idxmax(), 'SKU']
    dd.append(top_sku)
    
    unsequenced = list(matrix.columns)
    unsequenced.remove(top_sku)
    
    for i in range(len(unsequenced)):
        j = matrix.loc[top_sku, unsequenced].idxmin()
        dd.append(j)
        top_sku = j 
        unsequenced.remove(j)
        
    return dd



def get_optimal_batch_size(
    current_inventory, forecast_demand, safety_stock, changeover_cost,
    holding_cost_per_unit, expiry_cost_per_unit, production_capacity, min_batch, max_batch
):

    if current_inventory >= (forecast_demand + safety_stock):
        return {"Recommendation": "Don't Produce", "Optimal Batch Size (Q)": 0}

    prob = pulp.LpProblem("Optimal_Batch_Size_Model", pulp.LpMinimize)


    Q = pulp.LpVariable("Q", lowBound=0, cat=pulp.LpInteger)
    Y = pulp.LpVariable("Y", cat=pulp.LpBinary) 

    ending_inventory = current_inventory + Q - forecast_demand

    today = pd.Timestamp(datetime.now().date())
    expiry_date = pd.to_datetime(forecast_results['Expiry_Date'].iloc[0])


    forecast_end_date = min(expiry_date, today + pd.Timedelta(days=14))

    expected_sales_before_expiry = (
        forecast_results[
            (forecast_results['ds'] >= today) &
            (forecast_results['ds'] <= forecast_end_date)
        ]['yhat'].sum()
    )

    expired_inventory = pulp.LpVariable("Expired_Inventory", lowBound=0, cat=pulp.LpContinuous)
    prob += expired_inventory >= (ending_inventory - expected_sales_before_expiry), "Calculate_Expiry"

    prob += (holding_cost_per_unit * ending_inventory + changeover_cost * Y + expiry_cost_per_unit * expired_inventory), "Total_Cost"


    prob += ending_inventory >= safety_stock, "Safety_Stock"
    prob += Q >= min_batch * Y, "Min_Batch"
    prob += Q <= max_batch * Y, "Max_Batch"
    prob += Q <= production_capacity * Y, "Capacity"

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    optimal_Q = Q.varValue if Q.varValue is not None else 0
    
    if optimal_Q>0:
        recommendation = "Produce"
    else:
        recommendation = "Don't Produce"    

    return {"Recommendation": recommendation, "Optimal Batch Size (Q)": optimal_Q}


# --- DASHBOARD UI ---
products = ['7 UP FIZZ 330ml CAN 24 Rs70', '7 UP FIZZ 400ml PET 30 Rs20 ZERO',
       '7UP FIZZ 300ml CAN 24 Rs40',
       'AD RUSH ULTIMATE PERF 300ml CAN 24 Rs60',
       'M ORANGE MID CAL 2.25L PET 9 RS90',
       'MIRINDA ORANGE MID CAL 2.25L PET 9 RS100',
       'MIRINDA ORANGE MID CAL 300ml CAN24 Rs40',
       'MIRINDA ORANGE MID CAL 330ml CAN24 Rs70',
       'MIRINDA ORANGE MID CAL 400ml PET 30 Rs20',
       'MOUNTAIN DEW MDC 1.25L PET 15 RS50',
       'MOUNTAIN DEW MDC 2.25L PET 9 RS90',
       'MOUNTAIN DEW MDC 300ML CAN 24 Rs40',
       'MOUNTAIN DEW MDC 330ML CAN 24 Rs70',
       'MOUNTAIN DEW MDC 400ML PET 30 RS20',
       'PEPSI BLACK 250 ML PET (3x8) Rs160',
       'PEPSI BLACK 300ml CAN 24 Rs40', 'PEPSI BLACK 300ML CAN 4X6 Rs240',
       'PEPSI BLACK 330ML CAN 24 Rs70', 'PEPSI BLACK 400ML PET 30 RS20',
       'PEPSI COLA 330ml CAN 24 Rs70',
       'PEPSI COLA MDC  2.25 L PET 9 RS100',
       'PEPSI COLA MDC 1.25 L PET 15 Rs50 PROMO',
       'PEPSI COLA MDC 2.25 L PET 9 Rs90',
       'PEPSI COLA MDC 300ML CAN 24 RS40',
       'PEPSI COLA MDC 300ML CAN 4X6 RS240',
       'PEPSI COLA MDC 330ML CAN 24 RS70',
       'PEPSI COLA MDC 400ml PET30 Rs20',
       'PEPSI COLA MDC 750ml PET 24 Rs35',
       'PEPSI COLA MDC 750ml PET 24 Rs40',
       'STING 250ML PET (3X8) RS 160 NF', 'STING 250ML PET 30 RS20 NF',
       'STING CLASSIC 180ML CAN 30 RS30']
NUM_COLS = 3 
cols = st.columns(NUM_COLS)

user_inputs = {}

for i, product in enumerate(products):
    
    # 2. The Magic Trick: (i % NUM_COLS) 
    # This makes the placement loop like this: 0, 1, 2, 0, 1, 2, 0, 1, 2...
    # Streamlit will automatically stack them vertically as the columns fill up!
    
    with cols[i % NUM_COLS]: 
        with st.container(border=True):
            st.subheader(product)
            
            # Original Inputs
            changeover_cost = st.number_input("Changeover Cost (C)", min_value=0.0, step=1.0, key=f"changeover_{product}")
            expiry_unit_cost = st.number_input("Cost of Unit Expired (C)", min_value=0.0, step=1.0, key=f"expiry_cost_{product}")
            lead_time = st.number_input("Lead Time (Days)", min_value=0.0, step=1.0, key=f"lead_{product}")
            service_level = st.selectbox("Service Level", options=["90%", "95%", "99%"], key=f"service_{product}")
            
            st.divider()
            
            # Required Solver Inputs
            holding_cost = st.number_input("Holding Cost per Unit", min_value=0.0, step=0.1, value=1.0, key=f"hold_{product}")
            production_capacity = st.number_input("Production Capacity", min_value=0.0, step=100.0, value=10000.0, key=f"cap_{product}")
            min_batch = st.number_input("Min Batch Size", min_value=0.0, step=100.0, value=1000.0, key=f"min_{product}")
            max_batch = st.number_input("Max Batch Size", min_value=0.0, step=100.0, value=5000.0, key=f"max_{product}")
            
            # Save inputs
            user_inputs[product] = {
                "changeover_cost": changeover_cost,
                "expiry_unit_cost": expiry_unit_cost,
                "lead_time": lead_time,
                "service_level": service_level,
                "holding_cost": holding_cost,
                "capacity": production_capacity,
                "min_batch": min_batch,
                "max_batch": max_batch
            }

st.markdown("---")

# --- CHANGEOVER MATRIX UI ---
changeover_matrix_df = pd.DataFrame(index=products, columns=products)
for from_product in products:
    for to_product in products:
        if from_product == to_product:
            changeover_matrix_df.loc[from_product, to_product] = 0.0
        else:
            destination_cost = user_inputs[to_product]["changeover_cost"]
            changeover_matrix_df.loc[from_product, to_product] = destination_cost

st.markdown("---")


# --- CALCULATION LOGIC ---
if st.button("Calculate Optimal Batch Size & Metrics", type="primary"):
    st.header("Calculation Results")
    
    if 'forecast_results' not in locals():
        st.warning("⚠️ Please load your `forecast_results` DataFrame into the code to see real results.")
    else:
        today = pd.Timestamp(datetime.now().date())
        results_list = []
        
        for product in products:
            prod_df = forecast_results[forecast_results['SKU_Name'] == product].copy()
            if prod_df.empty:
                continue
                
            inputs = user_inputs[product]
            z_val = Z_VALUES[inputs["service_level"]]
            
            # 1. Safety Stock
            prod_df['sigma'] = (prod_df['yhat_upper'] - prod_df['yhat_lower']) / 2.56
            avg_sigma = prod_df['sigma'].mean()
            safety_stock = z_val * avg_sigma * np.sqrt(inputs["lead_time"]) if inputs["lead_time"] > 0 else 0
            
            # 2. Expiry & Demand Data
            expiry_date = pd.to_datetime(prod_df.loc[prod_df['SKU_Name']==product, 'Expiry_Date'].iloc[0])
            current_inventory = prod_df.loc[prod_df['SKU_Name']==product, 'Current_Inventory'].iloc[0]

            forecast_end_date = min(expiry_date, today + pd.Timedelta(days=14))
            demand_period = prod_df[(prod_df['ds'] >= today) & (prod_df['ds'] <= forecast_end_date)]
            forecast_demand_until_expiry = demand_period['yhat'].sum()
            excess_inventory = max(0, current_inventory - forecast_demand_until_expiry)
            expiry_cost = inputs["expiry_unit_cost"] * excess_inventory
            
            # Total Forecast Demand
            total_forecast_demand = forecast_demand_until_expiry

            # 3. PuLP Optimization Solver
            opt_results = get_optimal_batch_size(
                current_inventory=current_inventory,
                forecast_demand=total_forecast_demand,
                safety_stock=safety_stock,
                changeover_cost=inputs["changeover_cost"],
                holding_cost_per_unit=inputs["holding_cost"],
                expiry_cost_per_unit=inputs["expiry_unit_cost"],
                production_capacity=inputs["capacity"],
                min_batch=inputs["min_batch"],
                max_batch=inputs["max_batch"]
            )
            
            # 4. Append everything to the table
            results_list.append({
                "SKU": product,
                "Recommendation": opt_results["Recommendation"],
                "Optimal Batch Size (Q)": round(opt_results["Optimal Batch Size (Q)"], 2),
                "Safety Stock": round(safety_stock, 2),
                "Forecasted Demand": round(total_forecast_demand, 2),
                "Excess Inventory": round(excess_inventory, 2),
                "Expiry Cost": round(expiry_cost, 2)
            })
            
        # --- DISPLAY BATCH SIZES ---
        st.subheader("Batch Size Recommendations")
        st.dataframe(pd.DataFrame(results_list), use_container_width=True)

        # --- CALCULATE & DISPLAY OPTIMAL SEQUENCE ---
        st.markdown("---")
        st.subheader("Optimal Production Sequence")
        
        # Filter for SKUs that actually need to be produced
        skus_to_produce = [res["SKU"] for res in results_list if res["Recommendation"] == "Produce"]
        
        if skus_to_produce:
            # Create a dictionary of demand just for the algorithm to use
            demand_dict = {res["SKU"]: res["Forecasted Demand"] for res in results_list}
            
            # Run the Greedy Algorithm
            final_sequence = greedy_logic(demand_dict, changeover_matrix_df)
            
            # Display visually using Streamlit metrics or arrows
            st.markdown("Based on Highest Forecast Demand and Lowest Changeover Cost:")
            
            # Format the output with arrows
            sequence_string = " ➔ ".join([f"**{sku}**" for sku in final_sequence])
            st.info(sequence_string)
            
        else:
            st.success("No SKUs require production based on current inventory and forecasts!")