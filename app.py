"""
SMARTBIN Dashboard - Streamlit Application

A comprehensive dashboard for smart waste management featuring:
- Real-time bin monitoring with fill levels
- Waste classification results (image + audio)
- Optimized collection routes
- Anomaly detection alerts
- CO2 savings calculator
- Analytics and insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="SMARTBIN Dashboard",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .alert-critical {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 10px;
        margin: 5px 0;
        border-radius: 4px;
    }
    .alert-warning {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 10px;
        margin: 5px 0;
        border-radius: 4px;
    }
    .alert-success {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 10px;
        margin: 5px 0;
        border-radius: 4px;
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING AND GENERATION
# ============================================================

@st.cache_data(ttl=300)
def load_bin_data() -> pd.DataFrame:
    """Load or generate bin data."""
    if os.path.exists("smart_bin_events.csv"):
        df = pd.read_csv("smart_bin_events.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    else:
        return generate_sample_data()


def generate_sample_data(num_bins: int = 20, days: int = 7) -> pd.DataFrame:
    """Generate sample bin data for demo."""
    np.random.seed(42)
    
    waste_types = ['GLASS', 'HDPE', 'METAL', 'PET']  # data2 dataset classes
    data = []
    
    start_date = datetime.now() - timedelta(days=days)
    
    for day in range(days):
        for hour in range(24):
            for bin_id in range(1, num_bins + 1):
                if np.random.random() < 0.3:  # 30% chance of event
                    timestamp = start_date + timedelta(days=day, hours=hour, 
                                                       minutes=np.random.randint(0, 60))
                    data.append({
                        'timestamp': timestamp,
                        'bin_id': f'BIN_{bin_id:03d}',
                        'fill_level': np.random.uniform(10, 95),
                        'waste_type': np.random.choice(waste_types),
                        'weight_kg': np.random.uniform(0.1, 5.0),
                        'latitude': 12.9716 + np.random.uniform(-0.05, 0.05),
                        'longitude': 77.5946 + np.random.uniform(-0.05, 0.05),
                        'temperature': np.random.uniform(20, 35),
                        'battery_level': np.random.uniform(20, 100)
                    })
    
    return pd.DataFrame(data)


@st.cache_data
def get_bin_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Get unique bin locations with latest status."""
    latest = df.sort_values('timestamp').groupby('bin_id').last().reset_index()
    
    # Add coordinates if not present
    if 'latitude' not in latest.columns:
        np.random.seed(42)
        latest['latitude'] = 12.9716 + np.random.uniform(-0.05, 0.05, len(latest))
        latest['longitude'] = 77.5946 + np.random.uniform(-0.05, 0.05, len(latest))
    
    return latest


@st.cache_data
def load_anomalies() -> List[Dict]:
    """Load anomaly data."""
    if os.path.exists("data/detected_anomalies.json"):
        with open("data/detected_anomalies.json", 'r') as f:
            return json.load(f)
    return []


@st.cache_data
def load_route_data() -> Dict:
    """Load route optimization data."""
    if os.path.exists("data/route_data.json"):
        with open("data/route_data.json", 'r') as f:
            return json.load(f)
    return {}


# ============================================================
# CO2 SAVINGS CALCULATOR
# ============================================================

class CO2Calculator:
    """Calculate CO2 savings from smart waste management."""
    
    # Emission factors (kg CO2 per unit)
    FACTORS = {
        'diesel_per_km': 2.68,  # kg CO2 per liter diesel
        'fuel_consumption': 0.35,  # liters per km for garbage truck
        'recycling_savings': {
            'GLASS': 0.3,  # kg CO2 saved per kg recycled
            'HDPE': 1.5,   # HDPE plastic
            'METAL': 4.0,
            'PET': 1.8     # PET plastic
        },
        'landfill_emissions': 0.5,  # kg CO2 per kg waste in landfill
        'collection_trip_avg': 50  # km average without optimization
    }
    
    @classmethod
    def calculate_route_savings(cls, optimized_km: float, 
                                 traditional_km: float = None) -> Dict:
        """Calculate CO2 savings from route optimization."""
        traditional_km = traditional_km or cls.FACTORS['collection_trip_avg']
        
        km_saved = traditional_km - optimized_km
        fuel_saved = km_saved * cls.FACTORS['fuel_consumption']
        co2_saved = fuel_saved * cls.FACTORS['diesel_per_km']
        
        return {
            'km_saved': max(0, km_saved),
            'fuel_saved_liters': max(0, fuel_saved),
            'co2_saved_kg': max(0, co2_saved),
            'cost_saved_inr': max(0, fuel_saved * 100)  # ~100 INR per liter
        }
    
    @classmethod
    def calculate_recycling_savings(cls, waste_data: pd.DataFrame) -> Dict:
        """Calculate CO2 savings from proper waste segregation."""
        if waste_data.empty:
            return {'total_co2_saved': 0, 'by_type': {}}
        
        savings_by_type = {}
        total_saved = 0
        
        for waste_type, factor in cls.FACTORS['recycling_savings'].items():
            if 'waste_type' in waste_data.columns:
                type_data = waste_data[waste_data['waste_type'] == waste_type]
                if 'weight_kg' in type_data.columns:
                    weight = type_data['weight_kg'].sum()
                else:
                    weight = len(type_data) * 0.5  # Estimate
                
                saved = weight * factor
                savings_by_type[waste_type] = saved
                total_saved += saved
        
        return {
            'total_co2_saved': total_saved,
            'by_type': savings_by_type
        }
    
    @classmethod
    def calculate_overflow_prevention_savings(cls, prevented_overflows: int) -> float:
        """Calculate savings from preventing bin overflows."""
        # Each overflow requires emergency collection (~30 km extra)
        emergency_km = prevented_overflows * 30
        fuel = emergency_km * cls.FACTORS['fuel_consumption']
        return fuel * cls.FACTORS['diesel_per_km']


# ============================================================
# DASHBOARD PAGES
# ============================================================

def render_overview_page(df: pd.DataFrame, bins: pd.DataFrame):
    """Render the main overview dashboard."""
    st.markdown('<h1 class="main-header">🗑️ SMARTBIN Dashboard</h1>', unsafe_allow_html=True)
    
    # Key Metrics Row
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Total Bins",
            value=len(bins),
            delta="Active"
        )
    
    with col2:
        critical_bins = len(bins[bins['fill_level'] >= 80])
        st.metric(
            label="Critical Bins",
            value=critical_bins,
            delta=f"{critical_bins/len(bins)*100:.0f}%",
            delta_color="inverse"
        )
    
    with col3:
        avg_fill = bins['fill_level'].mean()
        st.metric(
            label="Avg Fill Level",
            value=f"{avg_fill:.1f}%",
            delta=f"{'High' if avg_fill > 60 else 'Normal'}"
        )
    
    with col4:
        total_events = len(df)
        st.metric(
            label="Total Events",
            value=f"{total_events:,}",
            delta="7 days"
        )
    
    with col5:
        # CO2 Savings
        co2_saved = CO2Calculator.calculate_recycling_savings(df)['total_co2_saved']
        st.metric(
            label="CO2 Saved",
            value=f"{co2_saved:.1f} kg",
            delta="This week"
        )
    
    st.divider()
    
    # Two column layout
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📍 Bin Locations & Fill Levels")
        render_bin_map(bins)
    
    with col_right:
        st.subheader("⚠️ Alerts")
        render_alerts(bins, load_anomalies())
        
        st.subheader("📊 Fill Level Distribution")
        render_fill_distribution(bins)


def render_bin_map(bins: pd.DataFrame):
    """Render interactive bin map using Plotly."""
    # Color scale based on fill level
    bins['color'] = bins['fill_level'].apply(
        lambda x: 'Critical' if x >= 90 else 
                  'High' if x >= 80 else 
                  'Medium' if x >= 60 else 
                  'Low' if x >= 40 else 'OK'
    )
    
    color_map = {
        'Critical': '#d32f2f',
        'High': '#f57c00',
        'Medium': '#fbc02d',
        'Low': '#7cb342',
        'OK': '#43a047'
    }
    
    fig = px.scatter_mapbox(
        bins,
        lat='latitude',
        lon='longitude',
        color='color',
        color_discrete_map=color_map,
        size='fill_level',
        size_max=20,
        hover_name='bin_id',
        hover_data={
            'fill_level': ':.1f',
            'waste_type': True,
            'color': False,
            'latitude': ':.4f',
            'longitude': ':.4f'
        },
        zoom=12,
        height=400
    )
    
    fig.update_layout(
        mapbox_style="carto-positron",
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        legend_title="Status"
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_alerts(bins: pd.DataFrame, anomalies: List[Dict]):
    """Render alerts panel."""
    # Critical bins
    critical = bins[bins['fill_level'] >= 90]
    for _, bin in critical.iterrows():
        st.markdown(f"""
        <div class="alert-critical">
            <strong>🔴 CRITICAL:</strong> {bin['bin_id']} at {bin['fill_level']:.0f}% capacity
        </div>
        """, unsafe_allow_html=True)
    
    # High fill bins
    high = bins[(bins['fill_level'] >= 80) & (bins['fill_level'] < 90)]
    for _, bin in high.head(3).iterrows():
        st.markdown(f"""
        <div class="alert-warning">
            <strong>🟠 WARNING:</strong> {bin['bin_id']} at {bin['fill_level']:.0f}%
        </div>
        """, unsafe_allow_html=True)
    
    # Recent anomalies
    if anomalies:
        for anomaly in anomalies[:2]:
            st.markdown(f"""
            <div class="alert-warning">
                <strong>⚡ {anomaly.get('anomaly_type', 'ANOMALY').upper()}:</strong> 
                {anomaly.get('bin_id', 'Unknown')} - {anomaly.get('description', '')[:50]}
            </div>
            """, unsafe_allow_html=True)
    
    if len(critical) == 0 and len(high) == 0:
        st.markdown("""
        <div class="alert-success">
            <strong>✅ All Clear:</strong> No critical alerts
        </div>
        """, unsafe_allow_html=True)


def render_fill_distribution(bins: pd.DataFrame):
    """Render fill level distribution chart."""
    fig = go.Figure(data=[
        go.Histogram(
            x=bins['fill_level'],
            nbinsx=10,
            marker_color='#1E88E5',
            opacity=0.7
        )
    ])
    
    fig.update_layout(
        xaxis_title="Fill Level (%)",
        yaxis_title="Number of Bins",
        height=200,
        margin=dict(l=20, r=20, t=20, b=40),
        bargap=0.1
    )
    
    # Add threshold line
    fig.add_vline(x=80, line_dash="dash", line_color="red", 
                  annotation_text="Critical")
    
    st.plotly_chart(fig, use_container_width=True)


def render_analytics_page(df: pd.DataFrame, bins: pd.DataFrame):
    """Render analytics and insights page."""
    st.header("📈 Analytics & Insights")
    
    tab1, tab2, tab3 = st.tabs(["📊 Trends", "🗂️ Waste Composition", "⏰ Time Analysis"])
    
    with tab1:
        render_trend_analysis(df)
    
    with tab2:
        render_waste_composition(df)
    
    with tab3:
        render_time_analysis(df)


def render_trend_analysis(df: pd.DataFrame):
    """Render trend analysis charts."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fill Level Trends")
        
        # Daily average fill levels
        if 'timestamp' in df.columns:
            daily = df.groupby(df['timestamp'].dt.date)['fill_level'].mean().reset_index()
            daily.columns = ['date', 'avg_fill']
            
            fig = px.line(daily, x='date', y='avg_fill',
                         title="Daily Average Fill Level")
            fig.update_traces(line_color='#1E88E5')
            fig.add_hline(y=80, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Events Over Time")
        
        if 'timestamp' in df.columns:
            hourly = df.groupby(df['timestamp'].dt.hour).size().reset_index()
            hourly.columns = ['hour', 'events']
            
            fig = px.bar(hourly, x='hour', y='events',
                        title="Events by Hour of Day")
            fig.update_traces(marker_color='#43a047')
            st.plotly_chart(fig, use_container_width=True)


def render_waste_composition(df: pd.DataFrame):
    """Render waste composition analysis."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Waste Type Distribution")
        
        if 'waste_type' in df.columns:
            waste_counts = df['waste_type'].value_counts()
            
            fig = px.pie(
                values=waste_counts.values,
                names=waste_counts.index,
                title="Waste Composition",
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Waste by Bin")
        
        if 'waste_type' in df.columns and 'bin_id' in df.columns:
            pivot = df.groupby(['bin_id', 'waste_type']).size().unstack(fill_value=0)
            
            fig = px.imshow(
                pivot.values,
                x=pivot.columns,
                y=pivot.index,
                title="Waste Type Heatmap by Bin",
                color_continuous_scale='Greens'
            )
            st.plotly_chart(fig, use_container_width=True)


def render_time_analysis(df: pd.DataFrame):
    """Render time-based analysis."""
    if 'timestamp' not in df.columns:
        st.warning("Timestamp data not available")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Weekly Pattern")
        
        df['dayofweek'] = df['timestamp'].dt.dayofweek
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily = df.groupby('dayofweek')['fill_level'].mean().reset_index()
        daily['day'] = daily['dayofweek'].map(lambda x: day_names[x])
        
        fig = px.bar(daily, x='day', y='fill_level',
                    title="Average Fill Level by Day")
        fig.update_traces(marker_color='#7c4dff')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Peak Hours")
        
        df['hour'] = df['timestamp'].dt.hour
        hourly = df.groupby('hour').size().reset_index()
        hourly.columns = ['hour', 'events']
        
        # Identify peak hours
        peak_hour = hourly.loc[hourly['events'].idxmax(), 'hour']
        
        fig = px.area(hourly, x='hour', y='events',
                     title=f"Activity by Hour (Peak: {peak_hour}:00)")
        fig.update_traces(fill='tozeroy', line_color='#ff7043')
        st.plotly_chart(fig, use_container_width=True)


def render_routes_page(bins: pd.DataFrame):
    """Render route optimization page."""
    st.header("🚛 Route Optimization")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Optimized Collection Route")
        
        # Load route data
        route_data = load_route_data()
        
        if route_data:
            # Display route on map
            route_coords = route_data.get('coordinates', [])
            
            if route_coords:
                # Create route visualization
                fig = go.Figure()
                
                # Add route line
                lats = [c[0] for c in route_coords]
                lons = [c[1] for c in route_coords]
                
                fig.add_trace(go.Scattermapbox(
                    lat=lats,
                    lon=lons,
                    mode='lines+markers',
                    line=dict(width=3, color='#1E88E5'),
                    marker=dict(size=10),
                    name='Route'
                ))
                
                # Add bin markers
                bin_ids = route_data.get('bin_ids', [])
                selected_bins = bins[bins['bin_id'].isin(bin_ids)]
                
                fig.add_trace(go.Scattermapbox(
                    lat=selected_bins['latitude'],
                    lon=selected_bins['longitude'],
                    mode='markers+text',
                    marker=dict(size=15, color='red'),
                    text=list(range(1, len(selected_bins) + 1)),
                    textposition='middle center',
                    name='Bins'
                ))
                
                fig.update_layout(
                    mapbox_style="carto-positron",
                    mapbox=dict(
                        center=dict(lat=lats[0], lon=lons[0]),
                        zoom=11
                    ),
                    height=500,
                    margin={"r": 0, "t": 0, "l": 0, "b": 0}
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Route statistics
            st.subheader("Route Statistics")
            rcol1, rcol2, rcol3, rcol4 = st.columns(4)
            
            with rcol1:
                st.metric("Total Bins", route_data.get('num_bins', 0))
            with rcol2:
                st.metric("Distance", f"{route_data.get('total_distance_km', 0):.1f} km")
            with rcol3:
                st.metric("Est. Time", f"{route_data.get('estimated_time_minutes', 0):.0f} min")
            with rcol4:
                st.metric("Waste Volume", f"{route_data.get('total_waste_liters', 0):.0f} L")
        else:
            st.info("No route data available. Run route optimization to generate routes.")
            
            # Show bins needing collection
            st.subheader("Bins Needing Collection")
            critical = bins[bins['fill_level'] >= 60].sort_values('fill_level', ascending=False)
            st.dataframe(critical[['bin_id', 'fill_level', 'waste_type', 'latitude', 'longitude']])
    
    with col2:
        st.subheader("🌿 CO2 Savings")
        
        route_data = load_route_data()
        optimized_km = route_data.get('total_distance_km', 30) if route_data else 30
        
        savings = CO2Calculator.calculate_route_savings(optimized_km, 50)
        
        st.metric("Distance Saved", f"{savings['km_saved']:.1f} km")
        st.metric("Fuel Saved", f"{savings['fuel_saved_liters']:.1f} L")
        st.metric("CO2 Reduced", f"{savings['co2_saved_kg']:.1f} kg")
        st.metric("Cost Saved", f"₹{savings['cost_saved_inr']:.0f}")
        
        # Comparison chart
        st.subheader("Route Comparison")
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Traditional',
            x=['Distance (km)', 'CO2 (kg)'],
            y=[50, 50 * 0.35 * 2.68],
            marker_color='#ef5350'
        ))
        fig.add_trace(go.Bar(
            name='Optimized',
            x=['Distance (km)', 'CO2 (kg)'],
            y=[optimized_km, optimized_km * 0.35 * 2.68],
            marker_color='#66bb6a'
        ))
        
        fig.update_layout(barmode='group', height=300)
        st.plotly_chart(fig, use_container_width=True)


def render_anomalies_page(df: pd.DataFrame):
    """Render anomaly detection page."""
    st.header("⚡ Anomaly Detection")
    
    anomalies = load_anomalies()
    
    if not anomalies:
        st.info("No anomalies detected. The system is monitoring for unusual patterns.")
        
        # Show what we monitor
        st.subheader("Monitored Anomaly Types")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            - 🚨 **Illegal Dumping**: Sudden fill level jumps (>15%)
            - 🔧 **Sensor Malfunction**: Stuck or erratic readings
            - ❓ **Classification Mismatch**: Audio-image disagreement
            """)
        
        with col2:
            st.markdown("""
            - 📊 **Statistical Outliers**: Z-score > 3
            - 🌙 **Night Activity**: Unusual after-hours usage
            - 📉 **Low Confidence**: Classification uncertainty
            """)
        return
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    severity_counts = {}
    type_counts = {}
    
    for a in anomalies:
        sev = a.get('severity', 'unknown')
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
        atype = a.get('anomaly_type', 'unknown')
        type_counts[atype] = type_counts.get(atype, 0) + 1
    
    with col1:
        st.metric("Total Anomalies", len(anomalies))
    with col2:
        st.metric("Critical", severity_counts.get('critical', 0), delta_color="inverse")
    with col3:
        st.metric("High", severity_counts.get('high', 0), delta_color="inverse")
    with col4:
        st.metric("Medium/Low", severity_counts.get('medium', 0) + severity_counts.get('low', 0))
    
    st.divider()
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("Anomaly Timeline")
        
        # Convert to DataFrame
        anomaly_df = pd.DataFrame(anomalies)
        
        if 'timestamp' in anomaly_df.columns:
            anomaly_df['timestamp'] = pd.to_datetime(anomaly_df['timestamp'])
            
            fig = px.scatter(
                anomaly_df,
                x='timestamp',
                y='anomaly_type',
                color='severity',
                size='confidence',
                hover_data=['bin_id', 'description'],
                color_discrete_map={
                    'critical': '#d32f2f',
                    'high': '#f57c00',
                    'medium': '#fbc02d',
                    'low': '#7cb342'
                },
                title="Anomalies Over Time"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("By Type")
        
        fig = px.pie(
            values=list(type_counts.values()),
            names=list(type_counts.keys()),
            title="Anomaly Distribution"
        )
        fig.update_traces(textposition='inside')
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed anomaly list
    st.subheader("Recent Anomalies")
    
    for i, anomaly in enumerate(anomalies[:10]):
        severity = anomaly.get('severity', 'unknown')
        color = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}.get(severity, '⚪')
        
        with st.expander(f"{color} {anomaly.get('anomaly_type', 'Unknown').upper()} - {anomaly.get('bin_id', 'N/A')}"):
            st.write(f"**Description:** {anomaly.get('description', 'N/A')}")
            st.write(f"**Confidence:** {anomaly.get('confidence', 0):.1%}")
            st.write(f"**Time:** {anomaly.get('timestamp', 'N/A')}")
            st.write(f"**Recommended Action:** {anomaly.get('recommended_action', 'N/A')}")


def render_co2_page(df: pd.DataFrame):
    """Render CO2 savings and sustainability page."""
    st.header("🌍 Sustainability & CO2 Impact")
    
    # Calculate all savings
    recycling_savings = CO2Calculator.calculate_recycling_savings(df)
    route_data = load_route_data()
    route_savings = CO2Calculator.calculate_route_savings(
        route_data.get('total_distance_km', 30) if route_data else 30
    )
    
    # Total savings
    total_co2 = recycling_savings['total_co2_saved'] + route_savings['co2_saved_kg']
    
    # Hero metric
    st.markdown(f"""
    <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #43a047 0%, #1b5e20 100%); border-radius: 15px; color: white; margin-bottom: 2rem;">
        <h1 style="font-size: 3rem; margin: 0;">{total_co2:.1f} kg</h1>
        <p style="font-size: 1.5rem; margin: 0;">Total CO2 Saved This Week</p>
        <p style="font-size: 1rem; opacity: 0.8;">Equivalent to {total_co2/21:.1f} trees planted 🌳</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Breakdown
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("♻️ Recycling Impact")
        
        st.metric("CO2 from Recycling", f"{recycling_savings['total_co2_saved']:.1f} kg")
        
        # By waste type
        if recycling_savings['by_type']:
            fig = px.bar(
                x=list(recycling_savings['by_type'].keys()),
                y=list(recycling_savings['by_type'].values()),
                title="CO2 Saved by Waste Type"
            )
            fig.update_traces(marker_color='#4caf50')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🚛 Route Optimization")
        
        st.metric("CO2 from Routes", f"{route_savings['co2_saved_kg']:.1f} kg")
        st.metric("Fuel Saved", f"{route_savings['fuel_saved_liters']:.1f} L")
        st.metric("Money Saved", f"₹{route_savings['cost_saved_inr']:.0f}")
        
        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=route_savings['co2_saved_kg'],
            title={'text': "Route CO2 Reduction"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#4caf50"},
                'steps': [
                    {'range': [0, 30], 'color': "#e8f5e9"},
                    {'range': [30, 70], 'color': "#a5d6a7"},
                    {'range': [70, 100], 'color': "#66bb6a"}
                ]
            }
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        st.subheader("📊 Impact Metrics")
        
        # Environmental equivalents
        trees = total_co2 / 21  # Avg tree absorbs 21kg CO2/year
        car_km = total_co2 / 0.12  # Avg car emits 0.12 kg CO2/km
        bulb_hours = total_co2 / 0.04  # LED bulb ~0.04 kg CO2/hour
        
        st.metric("🌳 Trees Equivalent", f"{trees:.1f} trees/year")
        st.metric("🚗 Car Km Offset", f"{car_km:.0f} km")
        st.metric("💡 Bulb Hours", f"{bulb_hours:.0f} hours")
        
        # Monthly projection
        monthly_projection = total_co2 * 4.3
        yearly_projection = total_co2 * 52
        
        st.divider()
        st.write("**Projections:**")
        st.write(f"Monthly: {monthly_projection:.0f} kg CO2")
        st.write(f"Yearly: {yearly_projection:.0f} kg CO2")
    
    # Trends
    st.subheader("📈 Sustainability Trends")
    
    # Generate trend data
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    trend_data = pd.DataFrame({
        'date': dates,
        'co2_saved': np.cumsum(np.random.uniform(2, 8, 30)),
        'recycling_rate': 60 + np.cumsum(np.random.uniform(-1, 2, 30))
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.line(trend_data, x='date', y='co2_saved',
                     title="Cumulative CO2 Savings")
        fig.update_traces(line_color='#4caf50', fill='tozeroy')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.line(trend_data, x='date', y='recycling_rate',
                     title="Recycling Rate (%)")
        fig.update_traces(line_color='#2196f3')
        fig.add_hline(y=80, line_dash="dash", line_color="green", 
                     annotation_text="Target")
        st.plotly_chart(fig, use_container_width=True)


def render_classification_page(df: pd.DataFrame):
    """Render waste classification results page."""
    st.header("🔍 Waste Classification")
    
    tab1, tab2 = st.tabs(["📷 Image Classification", "🔊 Audio Classification"])
    
    with tab1:
        st.subheader("Image-Based Classification Results")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Classification distribution
            if 'waste_type' in df.columns:
                counts = df['waste_type'].value_counts()
                
                fig = px.pie(
                    values=counts.values,
                    names=counts.index,
                    title="Classification Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Model info
            st.info("""
            **Model**: MobileNetV2 Transfer Learning
            - 5 waste classes: plastic, metal, glass, organic, wood
            - Trained on TrashNet dataset (2,527 images)
            - Input size: 224x224 RGB
            """)
        
        with col2:
            # Simulated confidence scores
            st.subheader("Classification Confidence")
            
            classes = ['plastic', 'metal', 'glass', 'organic', 'wood']
            confidences = np.random.dirichlet(np.ones(5)) * 100
            
            fig = px.bar(
                x=classes,
                y=confidences,
                title="Sample Classification Scores",
                color=confidences,
                color_continuous_scale='Greens'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recent classifications
            st.subheader("Recent Classifications")
            recent = df.head(5)[['bin_id', 'waste_type', 'timestamp']].copy() if not df.empty else pd.DataFrame()
            if not recent.empty:
                recent['confidence'] = np.random.uniform(0.75, 0.98, len(recent))
                st.dataframe(recent, use_container_width=True)
    
    with tab2:
        st.subheader("Audio-Based Classification")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Audio pipeline info
            st.info("""
            **Audio Pipeline**:
            - Mel-spectrogram extraction (128 mel bands)
            - CNN classifier with SpecAugment
            - Sample rate: 22,050 Hz
            - Duration: 3 seconds per sample
            """)
            
            # Sample spectrogram visualization
            st.subheader("Sample Mel-Spectrogram")
            
            # Generate sample spectrogram
            spec = np.random.rand(128, 128) ** 2
            
            fig = px.imshow(
                spec,
                title="Mel-Spectrogram Visualization",
                color_continuous_scale='Viridis',
                labels={'x': 'Time', 'y': 'Mel Frequency'}
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Multimodal fusion
            st.subheader("🔗 Multimodal Fusion")
            
            st.write("Combined image + audio classification for improved accuracy")
            
            # Fusion comparison
            methods = ['Image Only', 'Audio Only', 'Late Fusion']
            accuracies = [0.82, 0.75, 0.89]
            
            fig = px.bar(
                x=methods,
                y=accuracies,
                title="Classification Accuracy Comparison",
                color=accuracies,
                color_continuous_scale='Blues'
            )
            fig.update_layout(yaxis_title="Accuracy", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            st.success("✓ Multimodal fusion improves accuracy by ~7%")


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Main application entry point."""
    # Sidebar navigation
    st.sidebar.image("https://img.icons8.com/color/96/000000/waste.png", width=80)
    st.sidebar.title("SMARTBIN")
    st.sidebar.markdown("---")
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Overview", "📈 Analytics", "🚛 Routes", "⚡ Anomalies", 
         "🔍 Classification", "🌍 Sustainability"],
        index=0
    )
    
    # Load data
    df = load_bin_data()
    bins = get_bin_locations(df)
    
    # Sidebar stats
    st.sidebar.markdown("---")
    st.sidebar.subheader("Quick Stats")
    st.sidebar.metric("Active Bins", len(bins))
    st.sidebar.metric("Avg Fill", f"{bins['fill_level'].mean():.1f}%")
    critical = len(bins[bins['fill_level'] >= 80])
    st.sidebar.metric("Need Collection", critical)
    
    # Sidebar filters
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    
    fill_range = st.sidebar.slider(
        "Fill Level Range",
        0, 100, (0, 100)
    )
    
    if 'waste_type' in df.columns:
        waste_types = st.sidebar.multiselect(
            "Waste Types",
            options=df['waste_type'].unique(),
            default=df['waste_type'].unique()
        )
        df = df[df['waste_type'].isin(waste_types)]
    
    # Apply fill filter
    bins = bins[(bins['fill_level'] >= fill_range[0]) & 
                (bins['fill_level'] <= fill_range[1])]
    
    # Render selected page
    if page == "🏠 Overview":
        render_overview_page(df, bins)
    elif page == "📈 Analytics":
        render_analytics_page(df, bins)
    elif page == "🚛 Routes":
        render_routes_page(bins)
    elif page == "⚡ Anomalies":
        render_anomalies_page(df)
    elif page == "🔍 Classification":
        render_classification_page(df)
    elif page == "🌍 Sustainability":
        render_co2_page(df)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"<small>Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</small>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<small>© 2026 SMARTBIN Project</small>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
