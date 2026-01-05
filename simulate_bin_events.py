#!/usr/bin/env python3
"""
Smart Waste Bin IoT Event Simulator

Generates realistic time-series data for smart waste bins including:
- bin_id, latitude, longitude, timestamp
- image_path, audio_path, fill_level, waste_type
"""

import csv
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any


# Configuration
NUM_BINS = 20
DAYS_OF_DATA = 7
EVENTS_PER_BIN_PER_DAY = (4, 12)  # Min and max events per bin per day

# Waste types with relative probabilities (matching data2 dataset)
WASTE_TYPES = [
    ("GLASS", 0.20),
    ("HDPE", 0.30),
    ("METAL", 0.25),
    ("PET", 0.25),
]

# Bin locations (simulating bins spread across a city)
# Using coordinates around a central point (example: Chennai, India)
CENTER_LAT = 13.0827
CENTER_LON = 80.2707
LOCATION_SPREAD = 0.05  # Degrees spread for bin locations


def generate_bin_locations(num_bins: int) -> List[Dict[str, Any]]:
    """Generate fixed locations for waste bins."""
    bins = []
    for i in range(num_bins):
        bin_data = {
            "bin_id": f"BIN_{i+1:03d}",
            "latitude": round(CENTER_LAT + random.uniform(-LOCATION_SPREAD, LOCATION_SPREAD), 6),
            "longitude": round(CENTER_LON + random.uniform(-LOCATION_SPREAD, LOCATION_SPREAD), 6),
            "base_fill_rate": random.uniform(0.5, 2.0),  # Fill rate multiplier
        }
        bins.append(bin_data)
    return bins


def weighted_choice(choices: List[tuple]) -> str:
    """Select a random item based on weights."""
    items, weights = zip(*choices)
    return random.choices(items, weights=weights, k=1)[0]


def generate_fill_level(current_level: float, hours_passed: float, fill_rate: float) -> float:
    """
    Generate realistic fill level based on time passed.
    Fill level increases over time with some randomness.
    Bins are emptied when they reach ~90% (reset to low level).
    """
    # Base fill increase per hour
    base_increase = 2.0 * fill_rate
    
    # Add some randomness
    increase = base_increase * hours_passed * random.uniform(0.5, 1.5)
    
    new_level = current_level + increase
    
    # If bin is nearly full, simulate emptying
    if new_level >= 90:
        # Bin was emptied, start from low level
        new_level = random.uniform(5, 15)
    
    return round(min(new_level, 100), 1)


def generate_image_path(bin_id: str, timestamp: datetime, waste_type: str) -> str:
    """Generate a realistic image path for the event."""
    date_str = timestamp.strftime("%Y%m%d")
    time_str = timestamp.strftime("%H%M%S")
    return f"/data/images/{bin_id}/{date_str}/{waste_type}_{time_str}.jpg"


def generate_audio_path(bin_id: str, timestamp: datetime) -> str:
    """Generate a realistic audio path for the event."""
    date_str = timestamp.strftime("%Y%m%d")
    time_str = timestamp.strftime("%H%M%S")
    return f"/data/audio/{bin_id}/{date_str}/disposal_{time_str}.wav"


def generate_events(bins: List[Dict], start_date: datetime, days: int) -> List[Dict[str, Any]]:
    """Generate IoT events for all bins over the specified period."""
    events = []
    
    for bin_data in bins:
        bin_id = bin_data["bin_id"]
        latitude = bin_data["latitude"]
        longitude = bin_data["longitude"]
        fill_rate = bin_data["base_fill_rate"]
        
        # Track fill level per bin
        current_fill = random.uniform(10, 30)  # Starting fill level
        last_event_time = start_date
        
        for day in range(days):
            current_day = start_date + timedelta(days=day)
            
            # Generate random number of events for this day
            num_events = random.randint(*EVENTS_PER_BIN_PER_DAY)
            
            # Generate event times for this day (mostly during daytime)
            event_hours = []
            for _ in range(num_events):
                # Weight towards daytime hours (6 AM - 10 PM)
                if random.random() < 0.85:
                    hour = random.gauss(14, 4)  # Peak around 2 PM
                    hour = max(6, min(22, hour))
                else:
                    hour = random.uniform(0, 24)
                
                minute = random.randint(0, 59)
                second = random.randint(0, 59)
                event_hours.append((hour, minute, second))
            
            # Sort events by time
            event_hours.sort()
            
            for hour, minute, second in event_hours:
                event_time = current_day.replace(
                    hour=int(hour),
                    minute=minute,
                    second=second,
                    microsecond=random.randint(0, 999999)
                )
                
                # Calculate hours since last event
                hours_passed = (event_time - last_event_time).total_seconds() / 3600
                
                # Update fill level
                current_fill = generate_fill_level(current_fill, hours_passed, fill_rate)
                
                # Select waste type
                waste_type = weighted_choice(WASTE_TYPES)
                
                # Create event record
                event = {
                    "bin_id": bin_id,
                    "latitude": latitude,
                    "longitude": longitude,
                    "timestamp": event_time.isoformat(),
                    "image_path": generate_image_path(bin_id, event_time, waste_type),
                    "audio_path": generate_audio_path(bin_id, event_time),
                    "fill_level": current_fill,
                    "waste_type": waste_type,
                }
                events.append(event)
                last_event_time = event_time
    
    return events


def save_to_csv(events: List[Dict[str, Any]], filename: str) -> None:
    """Save events to a CSV file."""
    if not events:
        print("No events to save.")
        return
    
    fieldnames = [
        "bin_id",
        "latitude",
        "longitude",
        "timestamp",
        "image_path",
        "audio_path",
        "fill_level",
        "waste_type",
    ]
    
    with open(filename, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(events)
    
    print(f"Saved {len(events)} events to {filename}")


def print_summary(events: List[Dict[str, Any]]) -> None:
    """Print a summary of the generated data."""
    print("\n" + "=" * 50)
    print("SMART BIN IoT EVENT SIMULATION SUMMARY")
    print("=" * 50)
    
    # Count by bin
    bin_counts = {}
    waste_counts = {}
    fill_levels = []
    
    for event in events:
        bin_id = event["bin_id"]
        waste_type = event["waste_type"]
        
        bin_counts[bin_id] = bin_counts.get(bin_id, 0) + 1
        waste_counts[waste_type] = waste_counts.get(waste_type, 0) + 1
        fill_levels.append(event["fill_level"])
    
    print(f"\nTotal Events: {len(events)}")
    print(f"Number of Bins: {len(bin_counts)}")
    print(f"Date Range: {DAYS_OF_DATA} days")
    
    print(f"\nEvents per Bin (min/max/avg):")
    counts = list(bin_counts.values())
    print(f"  Min: {min(counts)}, Max: {max(counts)}, Avg: {sum(counts)/len(counts):.1f}")
    
    print(f"\nFill Level Statistics:")
    print(f"  Min: {min(fill_levels):.1f}%")
    print(f"  Max: {max(fill_levels):.1f}%")
    print(f"  Avg: {sum(fill_levels)/len(fill_levels):.1f}%")
    
    print(f"\nWaste Type Distribution:")
    for waste_type, count in sorted(waste_counts.items(), key=lambda x: -x[1]):
        percentage = (count / len(events)) * 100
        print(f"  {waste_type:12}: {count:5} ({percentage:5.1f}%)")
    
    print("\n" + "=" * 50)


def main():
    """Main function to run the simulation."""
    print("Smart Waste Bin IoT Event Simulator")
    print("-" * 40)
    
    # Set random seed for reproducibility (optional)
    random.seed(42)
    
    # Generate bin locations
    print(f"Generating {NUM_BINS} bin locations...")
    bins = generate_bin_locations(NUM_BINS)
    
    # Set start date
    start_date = datetime(2026, 1, 1, 0, 0, 0)
    
    # Generate events
    print(f"Generating events for {DAYS_OF_DATA} days...")
    events = generate_events(bins, start_date, DAYS_OF_DATA)
    
    # Sort events by timestamp
    events.sort(key=lambda x: x["timestamp"])
    
    # Save to CSV
    output_file = "smart_bin_events.csv"
    save_to_csv(events, output_file)
    
    # Print summary
    print_summary(events)
    
    # Show sample events
    print("\nSample Events (first 5):")
    print("-" * 40)
    for event in events[:5]:
        print(f"  Bin: {event['bin_id']}")
        print(f"    Time: {event['timestamp']}")
        print(f"    Location: ({event['latitude']}, {event['longitude']})")
        print(f"    Fill: {event['fill_level']}%, Type: {event['waste_type']}")
        print(f"    Image: {event['image_path']}")
        print()


if __name__ == "__main__":
    main()
