"""
Route Optimization Algorithm for Garbage Collection Vehicles

Features:
1. Selects bins predicted to overflow soon based on fill levels
2. Computes shortest collection route using:
   - Greedy Nearest-Neighbor algorithm
   - OR-Tools (if available) for optimal TSP solution
3. Visualizes routes on interactive maps
4. Supports multiple vehicles and capacity constraints
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import json
import os
import math
from enum import Enum

# Try to import OR-Tools for optimal routing
try:
    from ortools.constraint_solver import routing_enums_pb2
    from ortools.constraint_solver import pywrapcp
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False
    print("Note: OR-Tools not installed. Using greedy algorithm only.")
    print("Install with: pip install ortools")

# Try to import folium for map visualization
try:
    import folium
    from folium import plugins
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    print("Note: Folium not installed. Map visualization disabled.")
    print("Install with: pip install folium")


class PriorityLevel(Enum):
    """Priority levels for bin collection."""
    CRITICAL = 1    # >90% full or predicted overflow
    HIGH = 2        # >80% full
    MEDIUM = 3      # >60% full
    LOW = 4         # <60% full
    SKIP = 5        # <30% full, can skip


@dataclass
class Bin:
    """Represents a waste bin with location and status."""
    bin_id: str
    latitude: float
    longitude: float
    fill_level: float  # Current fill level (0-100)
    predicted_fill: Optional[float] = None  # Predicted fill in X hours
    capacity_liters: float = 1000.0
    waste_type: str = "mixed"
    last_collected: Optional[datetime] = None
    priority: PriorityLevel = PriorityLevel.MEDIUM
    
    def __post_init__(self):
        self.priority = self._calculate_priority()
    
    def _calculate_priority(self) -> PriorityLevel:
        """Calculate collection priority based on fill level."""
        effective_fill = max(self.fill_level, self.predicted_fill or 0)
        
        if effective_fill >= 90:
            return PriorityLevel.CRITICAL
        elif effective_fill >= 80:
            return PriorityLevel.HIGH
        elif effective_fill >= 60:
            return PriorityLevel.MEDIUM
        elif effective_fill >= 30:
            return PriorityLevel.LOW
        else:
            return PriorityLevel.SKIP


@dataclass
class Vehicle:
    """Represents a garbage collection vehicle."""
    vehicle_id: str
    capacity_liters: float = 10000.0  # 10 cubic meters
    current_load: float = 0.0
    start_location: Tuple[float, float] = (0.0, 0.0)  # Depot location
    speed_kmh: float = 30.0  # Average speed in km/h
    
    def can_collect(self, bin: Bin) -> bool:
        """Check if vehicle can collect from this bin."""
        estimated_waste = bin.capacity_liters * (bin.fill_level / 100)
        return (self.current_load + estimated_waste) <= self.capacity_liters
    
    def collect(self, bin: Bin) -> float:
        """Collect waste from bin, return amount collected."""
        estimated_waste = bin.capacity_liters * (bin.fill_level / 100)
        collected = min(estimated_waste, self.capacity_liters - self.current_load)
        self.current_load += collected
        return collected


@dataclass
class Route:
    """Represents an optimized collection route."""
    vehicle_id: str
    bins: List[Bin]
    total_distance_km: float
    estimated_time_minutes: float
    total_waste_liters: float
    route_coordinates: List[Tuple[float, float]]
    
    def to_dict(self) -> Dict:
        return {
            "vehicle_id": self.vehicle_id,
            "num_bins": len(self.bins),
            "bin_ids": [b.bin_id for b in self.bins],
            "total_distance_km": round(self.total_distance_km, 2),
            "estimated_time_minutes": round(self.estimated_time_minutes, 1),
            "total_waste_liters": round(self.total_waste_liters, 1),
            "coordinates": self.route_coordinates
        }


@dataclass
class RouteOptimizerConfig:
    """Configuration for route optimization."""
    # Thresholds
    min_fill_threshold: float = 50.0  # Minimum fill level to consider
    critical_threshold: float = 80.0  # Critical fill level
    
    # Vehicle parameters
    vehicle_capacity_liters: float = 10000.0
    vehicle_speed_kmh: float = 30.0
    service_time_minutes: float = 5.0  # Time to empty each bin
    
    # Optimization parameters
    max_bins_per_route: int = 50
    max_route_distance_km: float = 100.0
    max_route_time_hours: float = 8.0
    
    # Depot location (default: center of city)
    depot_latitude: float = 12.9716  # Bangalore
    depot_longitude: float = 77.5946
    
    # Algorithm selection
    use_ortools: bool = True  # Use OR-Tools if available
    ortools_time_limit_seconds: int = 30


class DistanceCalculator:
    """Calculate distances between locations."""
    
    @staticmethod
    def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate the great circle distance between two points 
        on the earth (specified in decimal degrees).
        Returns distance in kilometers.
        """
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        
        # Earth's radius in kilometers
        r = 6371
        
        return c * r
    
    @staticmethod
    def build_distance_matrix(locations: List[Tuple[float, float]]) -> np.ndarray:
        """Build a distance matrix for all locations."""
        n = len(locations)
        matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                dist = DistanceCalculator.haversine(
                    locations[i][0], locations[i][1],
                    locations[j][0], locations[j][1]
                )
                matrix[i][j] = dist
                matrix[j][i] = dist
        
        return matrix


class GreedyRouter:
    """Greedy Nearest-Neighbor routing algorithm."""
    
    def __init__(self, config: RouteOptimizerConfig):
        self.config = config
    
    def solve(self, bins: List[Bin], depot: Tuple[float, float]) -> List[int]:
        """
        Solve TSP using nearest neighbor heuristic.
        Returns ordered list of bin indices.
        """
        if not bins:
            return []
        
        # Build locations list (depot + bins)
        locations = [depot] + [(b.latitude, b.longitude) for b in bins]
        distance_matrix = DistanceCalculator.build_distance_matrix(locations)
        
        n = len(locations)
        visited = [False] * n
        route = [0]  # Start at depot
        visited[0] = True
        
        current = 0
        for _ in range(n - 1):
            # Find nearest unvisited location
            nearest = -1
            min_dist = float('inf')
            
            for j in range(n):
                if not visited[j] and distance_matrix[current][j] < min_dist:
                    min_dist = distance_matrix[current][j]
                    nearest = j
            
            if nearest != -1:
                route.append(nearest)
                visited[nearest] = True
                current = nearest
        
        # Return to depot
        route.append(0)
        
        # Convert to bin indices (subtract 1 to account for depot)
        bin_order = [idx - 1 for idx in route[1:-1]]
        return bin_order


class ORToolsRouter:
    """OR-Tools based routing optimizer."""
    
    def __init__(self, config: RouteOptimizerConfig):
        self.config = config
    
    def solve(self, bins: List[Bin], depot: Tuple[float, float], 
              num_vehicles: int = 1) -> List[List[int]]:
        """
        Solve Vehicle Routing Problem using OR-Tools.
        Returns list of routes (each route is a list of bin indices).
        """
        if not ORTOOLS_AVAILABLE:
            raise RuntimeError("OR-Tools not installed")
        
        if not bins:
            return [[]]
        
        # Build locations list (depot + bins)
        locations = [depot] + [(b.latitude, b.longitude) for b in bins]
        distance_matrix = DistanceCalculator.build_distance_matrix(locations)
        
        # Convert to integers (OR-Tools requires integers)
        # Multiply by 1000 to preserve precision (meters)
        int_matrix = (distance_matrix * 1000).astype(int).tolist()
        
        # Create data model
        data = {
            'distance_matrix': int_matrix,
            'num_vehicles': num_vehicles,
            'depot': 0
        }
        
        # Create routing index manager
        manager = pywrapcp.RoutingIndexManager(
            len(data['distance_matrix']),
            data['num_vehicles'],
            data['depot']
        )
        
        # Create routing model
        routing = pywrapcp.RoutingModel(manager)
        
        # Create distance callback
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return data['distance_matrix'][from_node][to_node]
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Add distance constraint
        dimension_name = 'Distance'
        routing.AddDimension(
            transit_callback_index,
            0,  # no slack
            int(self.config.max_route_distance_km * 1000),  # max distance per vehicle
            True,  # start cumul to zero
            dimension_name
        )
        
        # Set search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = self.config.ortools_time_limit_seconds
        
        # Solve
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            routes = []
            for vehicle_id in range(data['num_vehicles']):
                route = []
                index = routing.Start(vehicle_id)
                while not routing.IsEnd(index):
                    node = manager.IndexToNode(index)
                    if node != 0:  # Skip depot
                        route.append(node - 1)  # Convert to bin index
                    index = solution.Value(routing.NextVar(index))
                routes.append(route)
            return routes
        else:
            # Fallback to greedy if OR-Tools fails
            greedy = GreedyRouter(self.config)
            return [greedy.solve(bins, depot)]


class RouteOptimizer:
    """Main route optimization system."""
    
    def __init__(self, config: Optional[RouteOptimizerConfig] = None):
        self.config = config or RouteOptimizerConfig()
        self.bins: Dict[str, Bin] = {}
        self.vehicles: Dict[str, Vehicle] = {}
        self.routes: List[Route] = []
    
    def add_bin(self, bin: Bin):
        """Add a bin to the system."""
        self.bins[bin.bin_id] = bin
    
    def add_bins_from_data(self, data: pd.DataFrame, 
                           lat_col: str = "latitude",
                           lon_col: str = "longitude",
                           fill_col: str = "fill_level",
                           id_col: str = "bin_id"):
        """Add bins from a DataFrame."""
        for _, row in data.iterrows():
            bin = Bin(
                bin_id=str(row.get(id_col, f"BIN_{len(self.bins)}")),
                latitude=row[lat_col],
                longitude=row[lon_col],
                fill_level=row[fill_col],
                predicted_fill=row.get("predicted_fill"),
                waste_type=row.get("waste_type", "mixed")
            )
            self.add_bin(bin)
    
    def add_vehicle(self, vehicle: Vehicle):
        """Add a vehicle to the fleet."""
        self.vehicles[vehicle.vehicle_id] = vehicle
    
    def select_bins_for_collection(self, 
                                    min_fill: Optional[float] = None,
                                    max_bins: Optional[int] = None,
                                    priority_filter: Optional[List[PriorityLevel]] = None
                                    ) -> List[Bin]:
        """Select bins that need collection based on criteria."""
        min_fill = min_fill or self.config.min_fill_threshold
        max_bins = max_bins or self.config.max_bins_per_route
        
        # Filter bins
        candidates = []
        for bin in self.bins.values():
            effective_fill = max(bin.fill_level, bin.predicted_fill or 0)
            
            if effective_fill >= min_fill:
                if priority_filter is None or bin.priority in priority_filter:
                    candidates.append(bin)
        
        # Sort by priority and fill level
        candidates.sort(key=lambda b: (b.priority.value, -b.fill_level))
        
        return candidates[:max_bins]
    
    def optimize_route(self, bins: List[Bin], 
                       vehicle: Optional[Vehicle] = None,
                       use_ortools: Optional[bool] = None) -> Route:
        """
        Optimize collection route for given bins.
        
        Args:
            bins: List of bins to collect from
            vehicle: Vehicle to use (creates default if None)
            use_ortools: Whether to use OR-Tools (default from config)
        
        Returns:
            Optimized Route object
        """
        if not bins:
            return Route(
                vehicle_id="none",
                bins=[],
                total_distance_km=0,
                estimated_time_minutes=0,
                total_waste_liters=0,
                route_coordinates=[]
            )
        
        use_ortools = use_ortools if use_ortools is not None else self.config.use_ortools
        depot = (self.config.depot_latitude, self.config.depot_longitude)
        
        # Get optimized order
        if use_ortools and ORTOOLS_AVAILABLE:
            router = ORToolsRouter(self.config)
            try:
                routes = router.solve(bins, depot, num_vehicles=1)
                bin_order = routes[0] if routes else list(range(len(bins)))
            except Exception as e:
                print(f"OR-Tools failed: {e}, falling back to greedy")
                router = GreedyRouter(self.config)
                bin_order = router.solve(bins, depot)
        else:
            router = GreedyRouter(self.config)
            bin_order = router.solve(bins, depot)
        
        # Reorder bins
        ordered_bins = [bins[i] for i in bin_order]
        
        # Calculate route metrics
        route_coords = [depot]
        total_distance = 0.0
        total_waste = 0.0
        
        prev_loc = depot
        for bin in ordered_bins:
            loc = (bin.latitude, bin.longitude)
            route_coords.append(loc)
            
            # Distance from previous location
            dist = DistanceCalculator.haversine(
                prev_loc[0], prev_loc[1], loc[0], loc[1]
            )
            total_distance += dist
            
            # Waste estimation
            total_waste += bin.capacity_liters * (bin.fill_level / 100)
            
            prev_loc = loc
        
        # Return to depot
        total_distance += DistanceCalculator.haversine(
            prev_loc[0], prev_loc[1], depot[0], depot[1]
        )
        route_coords.append(depot)
        
        # Calculate time (travel + service)
        travel_time = (total_distance / self.config.vehicle_speed_kmh) * 60  # minutes
        service_time = len(ordered_bins) * self.config.service_time_minutes
        total_time = travel_time + service_time
        
        # Create vehicle if not provided
        if vehicle is None:
            vehicle = Vehicle(
                vehicle_id=f"V_{datetime.now().strftime('%H%M%S')}",
                capacity_liters=self.config.vehicle_capacity_liters
            )
        
        return Route(
            vehicle_id=vehicle.vehicle_id,
            bins=ordered_bins,
            total_distance_km=total_distance,
            estimated_time_minutes=total_time,
            total_waste_liters=total_waste,
            route_coordinates=route_coords
        )
    
    def optimize_multiple_routes(self, bins: List[Bin], 
                                  num_vehicles: int) -> List[Route]:
        """Optimize routes for multiple vehicles."""
        if not ORTOOLS_AVAILABLE:
            # Simple split for multiple vehicles without OR-Tools
            bins_per_vehicle = len(bins) // num_vehicles
            routes = []
            
            for i in range(num_vehicles):
                start = i * bins_per_vehicle
                end = start + bins_per_vehicle if i < num_vehicles - 1 else len(bins)
                vehicle_bins = bins[start:end]
                
                vehicle = Vehicle(
                    vehicle_id=f"V_{i+1}",
                    capacity_liters=self.config.vehicle_capacity_liters
                )
                
                route = self.optimize_route(vehicle_bins, vehicle, use_ortools=False)
                routes.append(route)
            
            return routes
        
        # Use OR-Tools VRP
        depot = (self.config.depot_latitude, self.config.depot_longitude)
        router = ORToolsRouter(self.config)
        
        try:
            vehicle_routes = router.solve(bins, depot, num_vehicles)
        except Exception as e:
            print(f"OR-Tools VRP failed: {e}")
            return self.optimize_multiple_routes(bins, num_vehicles)
        
        routes = []
        for i, bin_indices in enumerate(vehicle_routes):
            vehicle_bins = [bins[idx] for idx in bin_indices]
            vehicle = Vehicle(
                vehicle_id=f"V_{i+1}",
                capacity_liters=self.config.vehicle_capacity_liters
            )
            
            route = self.optimize_route(vehicle_bins, vehicle, use_ortools=False)
            route.vehicle_id = vehicle.vehicle_id
            routes.append(route)
        
        return routes
    
    def visualize_route(self, route: Route, 
                        output_path: str = "data/route_map.html",
                        show_fill_levels: bool = True) -> str:
        """
        Visualize route on an interactive map.
        
        Args:
            route: Route to visualize
            output_path: Path to save HTML map
            show_fill_levels: Whether to color-code bins by fill level
        
        Returns:
            Path to saved map
        """
        if not FOLIUM_AVAILABLE:
            print("Folium not available. Generating text-based route.")
            return self._generate_text_route(route, output_path)
        
        # Create map centered on depot
        center = route.route_coordinates[0] if route.route_coordinates else (12.9716, 77.5946)
        m = folium.Map(location=center, zoom_start=13, tiles='OpenStreetMap')
        
        # Add depot marker
        folium.Marker(
            location=center,
            popup="<b>Depot</b><br>Start/End Point",
            icon=folium.Icon(color='black', icon='home', prefix='fa'),
            tooltip="Depot"
        ).add_to(m)
        
        # Color scale for fill levels
        def get_fill_color(fill_level: float) -> str:
            if fill_level >= 90:
                return 'darkred'
            elif fill_level >= 80:
                return 'red'
            elif fill_level >= 60:
                return 'orange'
            elif fill_level >= 40:
                return 'yellow'
            else:
                return 'green'
        
        # Add bin markers with sequence numbers
        for i, bin in enumerate(route.bins, 1):
            color = get_fill_color(bin.fill_level) if show_fill_levels else 'blue'
            
            popup_html = f"""
            <div style="width: 200px">
                <h4>{bin.bin_id}</h4>
                <b>Stop #{i}</b><br>
                Fill Level: <b>{bin.fill_level:.1f}%</b><br>
                Priority: {bin.priority.name}<br>
                Type: {bin.waste_type}
            </div>
            """
            
            folium.Marker(
                location=(bin.latitude, bin.longitude),
                popup=folium.Popup(popup_html, max_width=250),
                icon=folium.DivIcon(
                    html=f'''
                    <div style="
                        background-color: {color};
                        border: 2px solid white;
                        border-radius: 50%;
                        width: 30px;
                        height: 30px;
                        text-align: center;
                        line-height: 30px;
                        color: white;
                        font-weight: bold;
                        font-size: 12px;
                        box-shadow: 0 2px 5px rgba(0,0,0,0.3);
                    ">{i}</div>
                    ''',
                    icon_size=(30, 30),
                    icon_anchor=(15, 15)
                ),
                tooltip=f"Stop {i}: {bin.bin_id} ({bin.fill_level:.0f}%)"
            ).add_to(m)
        
        # Draw route path
        if len(route.route_coordinates) > 1:
            folium.PolyLine(
                locations=route.route_coordinates,
                weight=4,
                color='#3388ff',
                opacity=0.8,
                dash_array='10',
                tooltip=f"Route Distance: {route.total_distance_km:.2f} km"
            ).add_to(m)
            
            # Add direction arrows
            plugins.AntPath(
                locations=route.route_coordinates,
                weight=4,
                color='#3388ff',
                pulse_color='#ffffff',
                delay=1000,
                dash_array=[10, 20]
            ).add_to(m)
        
        # Add route info box
        info_html = f"""
        <div style="
            position: fixed;
            bottom: 20px;
            left: 20px;
            z-index: 1000;
            background: white;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
        ">
            <h3 style="margin-top:0;">Route Summary</h3>
            <table style="border-collapse: collapse;">
                <tr><td><b>Vehicle:</b></td><td>{route.vehicle_id}</td></tr>
                <tr><td><b>Bins:</b></td><td>{len(route.bins)}</td></tr>
                <tr><td><b>Distance:</b></td><td>{route.total_distance_km:.2f} km</td></tr>
                <tr><td><b>Est. Time:</b></td><td>{route.estimated_time_minutes:.0f} min</td></tr>
                <tr><td><b>Waste:</b></td><td>{route.total_waste_liters:.0f} L</td></tr>
            </table>
        </div>
        """
        m.get_root().html.add_child(folium.Element(info_html))
        
        # Add legend
        legend_html = """
        <div style="
            position: fixed;
            bottom: 20px;
            right: 20px;
            z-index: 1000;
            background: white;
            padding: 10px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
            font-size: 12px;
        ">
            <b>Fill Level</b><br>
            <span style="color: darkred;">●</span> Critical (≥90%)<br>
            <span style="color: red;">●</span> High (≥80%)<br>
            <span style="color: orange;">●</span> Medium (≥60%)<br>
            <span style="color: yellow;">●</span> Low (≥40%)<br>
            <span style="color: green;">●</span> OK (<40%)
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Fit bounds to show all markers
        if route.route_coordinates:
            m.fit_bounds(route.route_coordinates)
        
        # Save map
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        m.save(output_path)
        
        return output_path
    
    def _generate_text_route(self, route: Route, output_path: str) -> str:
        """Generate text-based route visualization."""
        lines = [
            "=" * 60,
            "COLLECTION ROUTE",
            "=" * 60,
            f"Vehicle: {route.vehicle_id}",
            f"Total Bins: {len(route.bins)}",
            f"Total Distance: {route.total_distance_km:.2f} km",
            f"Estimated Time: {route.estimated_time_minutes:.0f} minutes",
            f"Total Waste: {route.total_waste_liters:.0f} liters",
            "",
            "ROUTE SEQUENCE:",
            "-" * 40
        ]
        
        lines.append("START: Depot")
        for i, bin in enumerate(route.bins, 1):
            priority_symbol = {
                PriorityLevel.CRITICAL: "🔴",
                PriorityLevel.HIGH: "🟠",
                PriorityLevel.MEDIUM: "🟡",
                PriorityLevel.LOW: "🟢",
                PriorityLevel.SKIP: "⚪"
            }.get(bin.priority, "⚪")
            
            lines.append(
                f"  {i}. {priority_symbol} {bin.bin_id} "
                f"({bin.fill_level:.0f}%) @ ({bin.latitude:.4f}, {bin.longitude:.4f})"
            )
        lines.append("END: Depot")
        lines.append("-" * 40)
        
        text = "\n".join(lines)
        
        # Save to file
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        txt_path = output_path.replace('.html', '.txt')
        with open(txt_path, 'w') as f:
            f.write(text)
        
        return txt_path
    
    def visualize_all_routes(self, routes: List[Route],
                              output_path: str = "data/all_routes_map.html") -> str:
        """Visualize multiple routes on a single map."""
        if not FOLIUM_AVAILABLE:
            print("Folium not available for multi-route visualization")
            return ""
        
        # Colors for different vehicles
        colors = ['blue', 'red', 'green', 'purple', 'orange', 'darkred', 'darkblue', 'darkgreen']
        
        # Create map
        if routes and routes[0].route_coordinates:
            center = routes[0].route_coordinates[0]
        else:
            center = (self.config.depot_latitude, self.config.depot_longitude)
        
        m = folium.Map(location=center, zoom_start=12, tiles='OpenStreetMap')
        
        # Add depot
        folium.Marker(
            location=center,
            popup="<b>Depot</b>",
            icon=folium.Icon(color='black', icon='home', prefix='fa')
        ).add_to(m)
        
        # Add each route
        all_coords = [center]
        for idx, route in enumerate(routes):
            color = colors[idx % len(colors)]
            
            # Add route line
            if route.route_coordinates:
                folium.PolyLine(
                    locations=route.route_coordinates,
                    weight=3,
                    color=color,
                    opacity=0.7,
                    tooltip=f"{route.vehicle_id}: {route.total_distance_km:.1f} km"
                ).add_to(m)
                all_coords.extend(route.route_coordinates)
            
            # Add bin markers
            for i, bin in enumerate(route.bins, 1):
                folium.CircleMarker(
                    location=(bin.latitude, bin.longitude),
                    radius=8,
                    color=color,
                    fill=True,
                    fillOpacity=0.7,
                    tooltip=f"{route.vehicle_id} - Stop {i}: {bin.bin_id}"
                ).add_to(m)
        
        # Fit bounds
        m.fit_bounds(all_coords)
        
        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        m.save(output_path)
        
        return output_path
    
    def export_route(self, route: Route, output_path: str):
        """Export route to JSON file."""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(route.to_dict(), f, indent=2)
        print(f"Route exported to: {output_path}")


def generate_sample_bins(num_bins: int = 20, 
                         center_lat: float = 12.9716,
                         center_lon: float = 77.5946,
                         radius_km: float = 5.0) -> List[Bin]:
    """Generate sample bins around a center point."""
    np.random.seed(42)
    bins = []
    
    for i in range(num_bins):
        # Random position within radius
        angle = np.random.uniform(0, 2 * np.pi)
        distance = np.random.uniform(0.5, radius_km)
        
        # Convert to lat/lon offset (approximate)
        lat_offset = (distance / 111) * np.cos(angle)
        lon_offset = (distance / (111 * np.cos(np.radians(center_lat)))) * np.sin(angle)
        
        lat = center_lat + lat_offset
        lon = center_lon + lon_offset
        
        # Random fill level (biased towards higher values for demo)
        fill = np.random.beta(2, 1.5) * 100
        
        # Predicted fill (slightly higher)
        predicted = min(100, fill + np.random.uniform(5, 15))
        
        waste_types = ['plastic', 'metal', 'glass', 'organic', 'mixed']
        
        bin = Bin(
            bin_id=f"BIN_{i+1:03d}",
            latitude=lat,
            longitude=lon,
            fill_level=fill,
            predicted_fill=predicted,
            waste_type=np.random.choice(waste_types)
        )
        bins.append(bin)
    
    return bins


def demo_route_optimization():
    """Demonstrate the route optimization system."""
    print("=" * 60)
    print("ROUTE OPTIMIZATION SYSTEM")
    print("=" * 60)
    print()
    
    # Configuration
    config = RouteOptimizerConfig(
        depot_latitude=12.9716,  # Bangalore
        depot_longitude=77.5946,
        min_fill_threshold=50.0,
        vehicle_capacity_liters=10000,
        max_bins_per_route=25,
        use_ortools=ORTOOLS_AVAILABLE
    )
    
    print(f"Configuration:")
    print(f"  Depot: ({config.depot_latitude}, {config.depot_longitude})")
    print(f"  Min Fill Threshold: {config.min_fill_threshold}%")
    print(f"  Vehicle Capacity: {config.vehicle_capacity_liters} L")
    print(f"  OR-Tools Available: {ORTOOLS_AVAILABLE}")
    print(f"  Folium Available: {FOLIUM_AVAILABLE}")
    print()
    
    # Create optimizer
    optimizer = RouteOptimizer(config)
    
    # Generate or load bins
    print("Generating sample bins...")
    bins = generate_sample_bins(num_bins=30, radius_km=8.0)
    
    for bin in bins:
        optimizer.add_bin(bin)
    
    print(f"Total bins: {len(optimizer.bins)}")
    print()
    
    # Show bin statistics
    fill_levels = [b.fill_level for b in bins]
    print("Bin Fill Level Statistics:")
    print(f"  Mean: {np.mean(fill_levels):.1f}%")
    print(f"  Min: {np.min(fill_levels):.1f}%")
    print(f"  Max: {np.max(fill_levels):.1f}%")
    print()
    
    # Priority distribution
    priority_counts = {}
    for bin in bins:
        p = bin.priority.name
        priority_counts[p] = priority_counts.get(p, 0) + 1
    
    print("Priority Distribution:")
    for priority, count in sorted(priority_counts.items()):
        print(f"  {priority}: {count} bins")
    print()
    
    # Select bins for collection
    print("=" * 60)
    print("SELECTING BINS FOR COLLECTION")
    print("=" * 60)
    
    selected_bins = optimizer.select_bins_for_collection(
        min_fill=50.0,
        priority_filter=[PriorityLevel.CRITICAL, PriorityLevel.HIGH, PriorityLevel.MEDIUM]
    )
    
    print(f"\nSelected {len(selected_bins)} bins for collection:")
    for bin in selected_bins[:10]:  # Show first 10
        print(f"  {bin.bin_id}: {bin.fill_level:.1f}% ({bin.priority.name})")
    if len(selected_bins) > 10:
        print(f"  ... and {len(selected_bins) - 10} more")
    print()
    
    # Optimize single route
    print("=" * 60)
    print("OPTIMIZING SINGLE VEHICLE ROUTE")
    print("=" * 60)
    
    route = optimizer.optimize_route(selected_bins)
    
    print(f"\nRoute Optimized:")
    print(f"  Vehicle: {route.vehicle_id}")
    print(f"  Bins to collect: {len(route.bins)}")
    print(f"  Total distance: {route.total_distance_km:.2f} km")
    print(f"  Estimated time: {route.estimated_time_minutes:.0f} minutes")
    print(f"  Total waste: {route.total_waste_liters:.0f} liters")
    print()
    
    print("Collection Sequence:")
    for i, bin in enumerate(route.bins[:10], 1):
        print(f"  {i}. {bin.bin_id} ({bin.fill_level:.0f}%)")
    if len(route.bins) > 10:
        print(f"  ... and {len(route.bins) - 10} more stops")
    print()
    
    # Visualize route
    print("=" * 60)
    print("VISUALIZING ROUTE")
    print("=" * 60)
    
    os.makedirs("data", exist_ok=True)
    map_path = optimizer.visualize_route(route, "data/collection_route.html")
    print(f"\nRoute visualization saved to: {map_path}")
    
    # Export route
    optimizer.export_route(route, "data/route_data.json")
    
    # Multi-vehicle optimization
    print()
    print("=" * 60)
    print("MULTI-VEHICLE OPTIMIZATION")
    print("=" * 60)
    
    num_vehicles = 3
    print(f"\nOptimizing for {num_vehicles} vehicles...")
    
    multi_routes = optimizer.optimize_multiple_routes(selected_bins, num_vehicles)
    
    print("\nMulti-Vehicle Route Summary:")
    total_distance = 0
    total_time = 0
    
    for i, r in enumerate(multi_routes, 1):
        print(f"\n  Vehicle {i} ({r.vehicle_id}):")
        print(f"    Bins: {len(r.bins)}")
        print(f"    Distance: {r.total_distance_km:.2f} km")
        print(f"    Time: {r.estimated_time_minutes:.0f} min")
        total_distance += r.total_distance_km
        total_time += r.estimated_time_minutes
    
    print(f"\n  Total Fleet Distance: {total_distance:.2f} km")
    print(f"  Max Route Time: {max(r.estimated_time_minutes for r in multi_routes):.0f} min")
    
    # Visualize all routes
    if FOLIUM_AVAILABLE:
        all_routes_path = optimizer.visualize_all_routes(multi_routes, "data/all_routes_map.html")
        print(f"\n  Multi-route map saved to: {all_routes_path}")
    
    # Load real data if available
    print()
    print("=" * 60)
    print("REAL DATA ANALYSIS")
    print("=" * 60)
    
    if os.path.exists("smart_bin_events.csv"):
        print("\nLoading real bin data...")
        df = pd.read_csv("smart_bin_events.csv")
        
        # Get latest fill level per bin
        latest = df.sort_values('timestamp').groupby('bin_id').last().reset_index()
        
        # Generate coordinates for real bins (simulate since we don't have real coords)
        real_optimizer = RouteOptimizer(config)
        real_bins = []
        
        for i, row in latest.iterrows():
            # Simulate coordinates around depot
            angle = (i / len(latest)) * 2 * np.pi
            distance = 2 + (hash(row['bin_id']) % 60) / 10  # 2-8 km
            
            lat = config.depot_latitude + (distance / 111) * np.cos(angle)
            lon = config.depot_longitude + (distance / (111 * np.cos(np.radians(config.depot_latitude)))) * np.sin(angle)
            
            bin = Bin(
                bin_id=row['bin_id'],
                latitude=lat,
                longitude=lon,
                fill_level=row['fill_level'],
                waste_type=row.get('waste_type', 'mixed')
            )
            real_bins.append(bin)
            real_optimizer.add_bin(bin)
        
        print(f"Loaded {len(real_bins)} bins from real data")
        
        # Select and optimize
        real_selected = real_optimizer.select_bins_for_collection(min_fill=60.0)
        print(f"Selected {len(real_selected)} bins (≥60% full)")
        
        if real_selected:
            real_route = real_optimizer.optimize_route(real_selected)
            print(f"\nReal Data Route:")
            print(f"  Bins: {len(real_route.bins)}")
            print(f"  Distance: {real_route.total_distance_km:.2f} km")
            print(f"  Time: {real_route.estimated_time_minutes:.0f} min")
            
            # Save visualization
            real_map = real_optimizer.visualize_route(real_route, "data/real_data_route.html")
            print(f"  Map saved to: {real_map}")
    
    print()
    print("=" * 60)
    print("ROUTE OPTIMIZATION COMPLETE")
    print("=" * 60)
    
    # Summary
    print("\nGenerated Files:")
    for f in ["data/collection_route.html", "data/route_data.json", 
              "data/all_routes_map.html", "data/real_data_route.html"]:
        if os.path.exists(f):
            print(f"  ✓ {f}")


if __name__ == "__main__":
    demo_route_optimization()
