import streamlit as st
import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px  
import glob

#Page Configuration
st.set_page_config(page_title="Feature Selection Dashboard", layout="wide")
st.title("Feature Selection Competitive Analysis")

#Data Loading
@st.cache_data
def load_and_parse_data(input_dir="benchmark_results"):
    csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
    
    if not csv_files:
        return None, [], [], [], {} 

    plot_data = {}
    datasets_set = set()
    metrics_set = set()
    percentages_set = set()
    algorithms_set = set() 

    KNOWN_METRICS = [
        "Sammon_stress", "Kruskal_stress", "Spearman",
        "Trustworthiness", "Continuity", "LCMC",
    ]

    for filepath in csv_files:
        basename = os.path.basename(filepath)
        
        if "time" in basename:
            continue
            
        name_only = os.path.splitext(basename)[0]
        percentage = name_only.split('_')[-1]
        
        if percentage not in ["10Percent", "100Percent"]:
            continue
            
        base_without_perc = name_only[:-(len(percentage) + 1)] 
        
        metric = None
        for known_m in KNOWN_METRICS:
            if base_without_perc.endswith(known_m):
                metric = known_m
                algorithm = base_without_perc[:-(len(known_m) + 1)]
                break
                
        if not metric:
            metric = base_without_perc.split('_')[-1]
            algorithm = "_".join(base_without_perc.split('_')[:-1])
            
        try:
            df = pd.read_csv(filepath, index_col="Dataset")
            
            df = df.reindex(sorted(df.columns, key=float), axis=1)
            
            x_coords = df.columns.astype(float)
        except Exception:
            continue

        if percentage not in plot_data:
            plot_data[percentage] = {}
        
        percentages_set.add(percentage)
        algorithms_set.add(algorithm) 
            
        for dataset_name in df.index:
            datasets_set.add(dataset_name)
            if dataset_name not in plot_data[percentage]:
                plot_data[percentage][dataset_name] = {}
                
            metrics_set.add(metric)
            if metric not in plot_data[percentage][dataset_name]:
                plot_data[percentage][dataset_name][metric] = {}
                
            y_coords = df.loc[dataset_name].values
            plot_data[percentage][dataset_name][metric][algorithm] = (x_coords, y_coords)

    sorted_algos = sorted(list(algorithms_set))
    palette = px.colors.qualitative.Plotly
    algo_color_map = {algo: palette[i % len(palette)] for i, algo in enumerate(sorted_algos)}

    return (
        plot_data, 
        sorted(list(datasets_set)), 
        sorted(list(metrics_set)), 
        sorted(list(percentages_set)),
        algo_color_map 
    )

plot_data, available_datasets, available_metrics, available_percentages, algo_color_map = load_and_parse_data()

if plot_data is None:
    st.error("No CSV files found in the 'benchmark_results' directory. Please check your folder structure.")
    st.stop()

#Top-Level Controls
st.markdown("### Dashboard Controls")

col1, col2, col3 = st.columns(3)

with col1:
    selected_dataset = st.selectbox("Select Dataset", available_datasets)

with col2:
    selected_metric = st.selectbox("Select Metric", available_metrics)

with col3:
    if len(available_percentages) > 0:
        selected_percentage = st.radio("Select Cutoff Range", available_percentages, horizontal=True)
    else:
        selected_percentage = None

st.divider() 

#Plotting
st.subheader(f"Performance: {selected_dataset} | {selected_metric} | {selected_percentage}")

try:
    algorithms_data = plot_data[selected_percentage][selected_dataset][selected_metric]
    
    if not algorithms_data:
        st.warning("No data available for this specific combination.")
    else:
        fig = go.Figure()
        
        CUSTOM_NAMES = {
            "SCFS": "SCFS",
            "MCFS": "MCFS",
            "VCSDFS": "VCSDFS",
            "Random": "Random",
            "Laplacian_Score": "Laplacian Score",
            "Correlation Feature Importance": "Correlation Feature Importance",
            "Variance Feature Importance": "Variance Feature Importance"
        }


        for algo_name in sorted(algorithms_data.keys()):
            x_val, y_val = algorithms_data[algo_name] 
            

            clean_name = CUSTOM_NAMES.get(algo_name, algo_name.replace('_', ' ').title())
            
            assigned_color = algo_color_map[algo_name]
            
            fig.add_trace(go.Scatter(
                x=x_val, 
                y=y_val, 
                mode='lines+markers', 
                name=clean_name,
                line=dict(width=2, shape='linear', color=assigned_color), 
                marker=dict(size=6, symbol='circle', color=assigned_color)
            ))
            
        fig.update_layout(
            xaxis_title="Feature Subset",
            yaxis_title="Score",
            template="plotly_white", 
            hovermode="x unified",   
            margin=dict(l=20, r=20, t=60, b=20),
            legend=dict(
                orientation="h",     
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(0,0,0,0)"
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
except KeyError:
    st.warning("No data available for this specific dataset/metric/cutoff combination.")
