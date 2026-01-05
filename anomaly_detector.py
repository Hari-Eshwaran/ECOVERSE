"""
Anomaly Detection System for Smart Waste Bins

Detects:
1. Illegal dumping (sudden fill-level jumps)
2. Sensor malfunction (erratic readings, impossible values)
3. Abnormal waste patterns (audio-image classification mismatch)

Uses confidence scores, statistical analysis, and rule-based detection.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from datetime import datetime, timedelta
from collections import deque
import json
import os


class AnomalyType(Enum):
    """Types of anomalies that can be detected."""
    ILLEGAL_DUMPING = "illegal_dumping"
    SENSOR_MALFUNCTION = "sensor_malfunction"
    AUDIO_IMAGE_MISMATCH = "audio_image_mismatch"
    ABNORMAL_FILL_RATE = "abnormal_fill_rate"
    IMPOSSIBLE_VALUE = "impossible_value"
    CONFIDENCE_ANOMALY = "confidence_anomaly"
    TEMPORAL_ANOMALY = "temporal_anomaly"
    PATTERN_ANOMALY = "pattern_anomaly"


class SeverityLevel(Enum):
    """Severity levels for detected anomalies."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Anomaly:
    """Represents a detected anomaly."""
    anomaly_type: AnomalyType
    severity: SeverityLevel
    confidence: float
    timestamp: datetime
    bin_id: str
    description: str
    details: Dict[str, Any] = field(default_factory=dict)
    recommended_action: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "anomaly_type": self.anomaly_type.value,
            "severity": self.severity.value,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
            "bin_id": self.bin_id,
            "description": self.description,
            "details": self.details,
            "recommended_action": self.recommended_action
        }


@dataclass
class AnomalyDetectorConfig:
    """Configuration for the anomaly detection system."""
    # Fill-level thresholds
    fill_jump_threshold: float = 15.0  # % jump in single event
    fill_jump_critical: float = 30.0   # % jump for critical alert
    max_fill_rate: float = 5.0         # Max % per minute (normal operation)
    min_fill_level: float = 0.0
    max_fill_level: float = 100.0
    
    # Confidence thresholds
    min_confidence_threshold: float = 0.3  # Below this is suspicious
    confidence_mismatch_threshold: float = 0.4  # Difference threshold
    
    # Audio-Image mismatch rules
    mismatch_confidence_threshold: float = 0.6  # Both must be above this
    
    # Statistical thresholds
    z_score_threshold: float = 3.0  # Standard deviations for anomaly
    rolling_window_size: int = 20   # Events for rolling statistics
    
    # Temporal thresholds
    min_event_interval: float = 1.0    # Minimum seconds between events
    max_event_interval: float = 86400  # Maximum seconds (24 hours)
    night_hours: Tuple[int, int] = (23, 5)  # Night period (suspicious activity)
    
    # Pattern detection
    pattern_window_hours: int = 24
    unusual_activity_threshold: float = 2.0  # Times normal rate
    
    # Sensor malfunction detection
    stuck_sensor_threshold: int = 10  # Same reading count
    oscillation_threshold: float = 5.0  # Rapid back-and-forth %
    oscillation_count: int = 5  # Number of oscillations


class BinStateTracker:
    """Tracks state history for a single bin."""
    
    def __init__(self, bin_id: str, config: AnomalyDetectorConfig):
        self.bin_id = bin_id
        self.config = config
        self.fill_history: deque = deque(maxlen=100)
        self.event_timestamps: deque = deque(maxlen=100)
        self.classification_history: deque = deque(maxlen=50)
        self.confidence_history: deque = deque(maxlen=50)
        self.last_fill_level: Optional[float] = None
        self.last_timestamp: Optional[datetime] = None
        self.consecutive_same_readings: int = 0
        self.last_reading_value: Optional[float] = None
        
    def update(self, fill_level: float, timestamp: datetime,
               image_class: Optional[str] = None, image_confidence: Optional[float] = None,
               audio_class: Optional[str] = None, audio_confidence: Optional[float] = None):
        """Update bin state with new reading."""
        self.fill_history.append(fill_level)
        self.event_timestamps.append(timestamp)
        
        # Track consecutive same readings (sensor stuck)
        if self.last_reading_value is not None:
            if abs(fill_level - self.last_reading_value) < 0.1:
                self.consecutive_same_readings += 1
            else:
                self.consecutive_same_readings = 0
        
        self.last_reading_value = fill_level
        
        if image_class and image_confidence:
            self.classification_history.append({
                "image_class": image_class,
                "image_confidence": image_confidence,
                "audio_class": audio_class,
                "audio_confidence": audio_confidence,
                "timestamp": timestamp
            })
            if image_confidence:
                self.confidence_history.append(image_confidence)
            if audio_confidence:
                self.confidence_history.append(audio_confidence)
        
        prev_fill = self.last_fill_level
        prev_time = self.last_timestamp
        self.last_fill_level = fill_level
        self.last_timestamp = timestamp
        
        return prev_fill, prev_time
    
    def get_fill_statistics(self) -> Dict[str, float]:
        """Calculate rolling statistics for fill levels."""
        if len(self.fill_history) < 2:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}
        
        fills = np.array(self.fill_history)
        return {
            "mean": float(np.mean(fills)),
            "std": float(np.std(fills)),
            "min": float(np.min(fills)),
            "max": float(np.max(fills))
        }
    
    def get_event_rate(self, window_hours: int = 1) -> float:
        """Calculate event rate (events per hour) in recent window."""
        if len(self.event_timestamps) < 2:
            return 0.0
        
        now = self.event_timestamps[-1]
        window_start = now - timedelta(hours=window_hours)
        recent_events = [t for t in self.event_timestamps if t >= window_start]
        return len(recent_events) / window_hours
    
    def detect_oscillation(self) -> bool:
        """Detect rapid oscillation in fill levels (sensor issue)."""
        if len(self.fill_history) < self.config.oscillation_count * 2:
            return False
        
        recent = list(self.fill_history)[-self.config.oscillation_count * 2:]
        diffs = np.diff(recent)
        sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
        
        # Check if differences are significant and alternating
        significant_diffs = np.abs(diffs) > self.config.oscillation_threshold
        return sign_changes >= self.config.oscillation_count and np.sum(significant_diffs) > len(diffs) * 0.5


class AnomalyDetector:
    """Main anomaly detection system for smart waste bins."""
    
    # Waste type compatibility matrix for audio-image matching (data2 dataset)
    COMPATIBLE_WASTE_TYPES = {
        "glass": ["glass"],  # Glass has distinctive sound
        "hdpe": ["hdpe", "pet"],  # HDPE and PET can sound similar (plastics)
        "metal": ["metal"],  # Metal has distinctive sound
        "pet": ["pet", "hdpe"],  # PET and HDPE can sound similar (plastics)
    }
    
    def __init__(self, config: Optional[AnomalyDetectorConfig] = None):
        self.config = config or AnomalyDetectorConfig()
        self.bin_trackers: Dict[str, BinStateTracker] = {}
        self.anomaly_history: List[Anomaly] = []
        self.global_statistics: Dict[str, Any] = {}
        
    def get_or_create_tracker(self, bin_id: str) -> BinStateTracker:
        """Get or create a state tracker for a bin."""
        if bin_id not in self.bin_trackers:
            self.bin_trackers[bin_id] = BinStateTracker(bin_id, self.config)
        return self.bin_trackers[bin_id]
    
    def detect_anomalies(self, event: Dict[str, Any]) -> List[Anomaly]:
        """
        Detect anomalies in a waste bin event.
        
        Args:
            event: Dictionary containing:
                - bin_id: str
                - timestamp: datetime or str
                - fill_level: float (0-100)
                - image_class: Optional[str]
                - image_confidence: Optional[float]
                - audio_class: Optional[str]
                - audio_confidence: Optional[float]
        
        Returns:
            List of detected anomalies
        """
        anomalies = []
        
        # Parse event data
        bin_id = event.get("bin_id", "unknown")
        timestamp = event.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        elif timestamp is None:
            timestamp = datetime.now()
            
        fill_level = event.get("fill_level", 0)
        image_class = event.get("image_class")
        image_confidence = event.get("image_confidence")
        audio_class = event.get("audio_class")
        audio_confidence = event.get("audio_confidence")
        
        # Get bin tracker and update state
        tracker = self.get_or_create_tracker(bin_id)
        prev_fill, prev_time = tracker.update(
            fill_level, timestamp,
            image_class, image_confidence,
            audio_class, audio_confidence
        )
        
        # Run all anomaly detection checks
        anomalies.extend(self._check_impossible_values(bin_id, fill_level, timestamp))
        anomalies.extend(self._check_fill_level_jump(bin_id, fill_level, prev_fill, timestamp))
        anomalies.extend(self._check_fill_rate(bin_id, fill_level, prev_fill, timestamp, prev_time))
        anomalies.extend(self._check_sensor_malfunction(bin_id, tracker, timestamp))
        anomalies.extend(self._check_confidence_anomaly(bin_id, image_confidence, audio_confidence, timestamp))
        anomalies.extend(self._check_audio_image_mismatch(
            bin_id, image_class, image_confidence, audio_class, audio_confidence, timestamp
        ))
        anomalies.extend(self._check_temporal_anomaly(bin_id, timestamp, prev_time, tracker))
        anomalies.extend(self._check_statistical_anomaly(bin_id, fill_level, tracker, timestamp))
        
        # Store detected anomalies
        self.anomaly_history.extend(anomalies)
        
        return anomalies
    
    def _check_impossible_values(self, bin_id: str, fill_level: float, 
                                  timestamp: datetime) -> List[Anomaly]:
        """Check for physically impossible sensor values."""
        anomalies = []
        
        if fill_level < self.config.min_fill_level:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.IMPOSSIBLE_VALUE,
                severity=SeverityLevel.HIGH,
                confidence=1.0,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Fill level below minimum: {fill_level}%",
                details={"fill_level": fill_level, "min_allowed": self.config.min_fill_level},
                recommended_action="Check sensor calibration and wiring"
            ))
        
        if fill_level > self.config.max_fill_level:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.IMPOSSIBLE_VALUE,
                severity=SeverityLevel.HIGH,
                confidence=1.0,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Fill level above maximum: {fill_level}%",
                details={"fill_level": fill_level, "max_allowed": self.config.max_fill_level},
                recommended_action="Check sensor calibration; possible overflow or sensor error"
            ))
        
        return anomalies
    
    def _check_fill_level_jump(self, bin_id: str, fill_level: float,
                                prev_fill: Optional[float], timestamp: datetime) -> List[Anomaly]:
        """Detect sudden jumps in fill level (potential illegal dumping)."""
        anomalies = []
        
        if prev_fill is None:
            return anomalies
        
        jump = fill_level - prev_fill
        
        # Large positive jump - illegal dumping
        if jump >= self.config.fill_jump_critical:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.ILLEGAL_DUMPING,
                severity=SeverityLevel.CRITICAL,
                confidence=min(1.0, jump / 50.0),  # Higher jump = higher confidence
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Critical fill level jump: {jump:.1f}% increase",
                details={
                    "previous_fill": prev_fill,
                    "current_fill": fill_level,
                    "jump_amount": jump
                },
                recommended_action="Investigate immediately; possible illegal bulk dumping"
            ))
        elif jump >= self.config.fill_jump_threshold:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.ILLEGAL_DUMPING,
                severity=SeverityLevel.MEDIUM,
                confidence=min(0.8, jump / 40.0),
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Suspicious fill level jump: {jump:.1f}% increase",
                details={
                    "previous_fill": prev_fill,
                    "current_fill": fill_level,
                    "jump_amount": jump
                },
                recommended_action="Review camera footage; may indicate unauthorized dumping"
            ))
        
        # Large negative jump - possible sensor issue or emptying
        if jump <= -self.config.fill_jump_critical:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.SENSOR_MALFUNCTION,
                severity=SeverityLevel.MEDIUM,
                confidence=0.6,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Unexpected fill level drop: {abs(jump):.1f}% decrease",
                details={
                    "previous_fill": prev_fill,
                    "current_fill": fill_level,
                    "drop_amount": abs(jump)
                },
                recommended_action="Verify if bin was emptied; check sensor if not scheduled"
            ))
        
        return anomalies
    
    def _check_fill_rate(self, bin_id: str, fill_level: float, prev_fill: Optional[float],
                         timestamp: datetime, prev_time: Optional[datetime]) -> List[Anomaly]:
        """Check if fill rate exceeds physically possible limits."""
        anomalies = []
        
        if prev_fill is None or prev_time is None:
            return anomalies
        
        time_diff = (timestamp - prev_time).total_seconds() / 60  # minutes
        if time_diff <= 0:
            return anomalies
        
        fill_rate = (fill_level - prev_fill) / time_diff  # % per minute
        
        if fill_rate > self.config.max_fill_rate:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.ABNORMAL_FILL_RATE,
                severity=SeverityLevel.HIGH,
                confidence=min(1.0, fill_rate / (self.config.max_fill_rate * 2)),
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Abnormally high fill rate: {fill_rate:.2f}%/min",
                details={
                    "fill_rate": fill_rate,
                    "max_normal_rate": self.config.max_fill_rate,
                    "time_interval_minutes": time_diff
                },
                recommended_action="Investigate for bulk dumping or sensor malfunction"
            ))
        
        return anomalies
    
    def _check_sensor_malfunction(self, bin_id: str, tracker: BinStateTracker,
                                   timestamp: datetime) -> List[Anomaly]:
        """Detect potential sensor malfunctions."""
        anomalies = []
        
        # Check for stuck sensor
        if tracker.consecutive_same_readings >= self.config.stuck_sensor_threshold:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.SENSOR_MALFUNCTION,
                severity=SeverityLevel.HIGH,
                confidence=min(1.0, tracker.consecutive_same_readings / 20),
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Sensor appears stuck: {tracker.consecutive_same_readings} identical readings",
                details={
                    "consecutive_same_readings": tracker.consecutive_same_readings,
                    "stuck_value": tracker.last_reading_value
                },
                recommended_action="Inspect sensor for physical blockage or malfunction"
            ))
        
        # Check for oscillating sensor
        if tracker.detect_oscillation():
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.SENSOR_MALFUNCTION,
                severity=SeverityLevel.MEDIUM,
                confidence=0.7,
                timestamp=timestamp,
                bin_id=bin_id,
                description="Sensor oscillation detected: erratic readings",
                details={
                    "recent_readings": list(tracker.fill_history)[-10:]
                },
                recommended_action="Check sensor connections and power supply"
            ))
        
        return anomalies
    
    def _check_confidence_anomaly(self, bin_id: str, image_confidence: Optional[float],
                                   audio_confidence: Optional[float], timestamp: datetime) -> List[Anomaly]:
        """Detect anomalies in classification confidence scores."""
        anomalies = []
        
        # Low image confidence
        if image_confidence is not None and image_confidence < self.config.min_confidence_threshold:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.CONFIDENCE_ANOMALY,
                severity=SeverityLevel.LOW,
                confidence=1.0 - image_confidence,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Low image classification confidence: {image_confidence:.2%}",
                details={
                    "image_confidence": image_confidence,
                    "threshold": self.config.min_confidence_threshold
                },
                recommended_action="Review image quality; may indicate unusual waste or camera issue"
            ))
        
        # Low audio confidence
        if audio_confidence is not None and audio_confidence < self.config.min_confidence_threshold:
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.CONFIDENCE_ANOMALY,
                severity=SeverityLevel.LOW,
                confidence=1.0 - audio_confidence,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Low audio classification confidence: {audio_confidence:.2%}",
                details={
                    "audio_confidence": audio_confidence,
                    "threshold": self.config.min_confidence_threshold
                },
                recommended_action="Check microphone; ambient noise may be affecting classification"
            ))
        
        # Large confidence mismatch between modalities
        if image_confidence is not None and audio_confidence is not None:
            conf_diff = abs(image_confidence - audio_confidence)
            if conf_diff > self.config.confidence_mismatch_threshold:
                anomalies.append(Anomaly(
                    anomaly_type=AnomalyType.CONFIDENCE_ANOMALY,
                    severity=SeverityLevel.MEDIUM,
                    confidence=conf_diff,
                    timestamp=timestamp,
                    bin_id=bin_id,
                    description=f"Large confidence difference between modalities: {conf_diff:.2%}",
                    details={
                        "image_confidence": image_confidence,
                        "audio_confidence": audio_confidence,
                        "difference": conf_diff
                    },
                    recommended_action="One sensor may be malfunctioning or environmental interference"
                ))
        
        return anomalies
    
    def _check_audio_image_mismatch(self, bin_id: str, image_class: Optional[str],
                                     image_confidence: Optional[float], audio_class: Optional[str],
                                     audio_confidence: Optional[float], timestamp: datetime) -> List[Anomaly]:
        """Detect mismatches between audio and image classifications."""
        anomalies = []
        
        if image_class is None or audio_class is None:
            return anomalies
        
        # Only check if both classifications have reasonable confidence
        min_conf = self.config.mismatch_confidence_threshold
        if (image_confidence is None or image_confidence < min_conf or
            audio_confidence is None or audio_confidence < min_conf):
            return anomalies
        
        # Normalize class names
        img_class = image_class.lower().strip()
        aud_class = audio_class.lower().strip()
        
        # Check compatibility
        compatible_types = self.COMPATIBLE_WASTE_TYPES.get(img_class, [img_class])
        
        if aud_class not in compatible_types and img_class != aud_class:
            # Calculate mismatch severity based on confidence
            combined_confidence = (image_confidence + audio_confidence) / 2
            
            # Determine severity based on how incompatible they are
            severity = SeverityLevel.MEDIUM
            if img_class == "glass" and aud_class not in ["glass"]:
                severity = SeverityLevel.HIGH  # Glass mismatch is very suspicious
            elif (img_class in ["metal", "plastic"] and aud_class in ["organic", "wood"]):
                severity = SeverityLevel.HIGH
            
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.AUDIO_IMAGE_MISMATCH,
                severity=severity,
                confidence=combined_confidence,
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Audio-image mismatch: image={img_class}, audio={aud_class}",
                details={
                    "image_class": img_class,
                    "image_confidence": image_confidence,
                    "audio_class": aud_class,
                    "audio_confidence": audio_confidence,
                    "compatible_types": compatible_types
                },
                recommended_action="Investigate waste item; possible misclassification or tampering"
            ))
        
        return anomalies
    
    def _check_temporal_anomaly(self, bin_id: str, timestamp: datetime,
                                 prev_time: Optional[datetime], tracker: BinStateTracker) -> List[Anomaly]:
        """Detect temporal anomalies (unusual timing patterns)."""
        anomalies = []
        
        # Check for activity during suspicious hours
        hour = timestamp.hour
        night_start, night_end = self.config.night_hours
        
        is_night = (hour >= night_start or hour < night_end)
        if is_night:
            # Check event rate during night
            night_rate = tracker.get_event_rate(window_hours=2)
            if night_rate > 2:  # More than 2 events per hour at night is suspicious
                anomalies.append(Anomaly(
                    anomaly_type=AnomalyType.TEMPORAL_ANOMALY,
                    severity=SeverityLevel.MEDIUM,
                    confidence=min(1.0, night_rate / 5),
                    timestamp=timestamp,
                    bin_id=bin_id,
                    description=f"Unusual night-time activity: {night_rate:.1f} events/hour",
                    details={
                        "hour": hour,
                        "event_rate": night_rate,
                        "night_hours": self.config.night_hours
                    },
                    recommended_action="Review overnight footage; possible unauthorized access"
                ))
        
        # Check for rapid successive events
        if prev_time is not None:
            interval = (timestamp - prev_time).total_seconds()
            if interval < self.config.min_event_interval:
                anomalies.append(Anomaly(
                    anomaly_type=AnomalyType.TEMPORAL_ANOMALY,
                    severity=SeverityLevel.LOW,
                    confidence=0.6,
                    timestamp=timestamp,
                    bin_id=bin_id,
                    description=f"Rapid successive events: {interval:.1f}s interval",
                    details={
                        "interval_seconds": interval,
                        "min_expected": self.config.min_event_interval
                    },
                    recommended_action="May indicate sensor bouncing or rapid dumping"
                ))
        
        return anomalies
    
    def _check_statistical_anomaly(self, bin_id: str, fill_level: float,
                                    tracker: BinStateTracker, timestamp: datetime) -> List[Anomaly]:
        """Detect statistical anomalies using z-score analysis."""
        anomalies = []
        
        stats = tracker.get_fill_statistics()
        if stats["std"] < 0.1:  # Not enough variation to detect anomalies
            return anomalies
        
        z_score = (fill_level - stats["mean"]) / stats["std"]
        
        if abs(z_score) > self.config.z_score_threshold:
            severity = SeverityLevel.MEDIUM if abs(z_score) < 4 else SeverityLevel.HIGH
            anomalies.append(Anomaly(
                anomaly_type=AnomalyType.PATTERN_ANOMALY,
                severity=severity,
                confidence=min(1.0, abs(z_score) / 5),
                timestamp=timestamp,
                bin_id=bin_id,
                description=f"Statistical outlier detected: z-score={z_score:.2f}",
                details={
                    "fill_level": fill_level,
                    "z_score": z_score,
                    "mean": stats["mean"],
                    "std": stats["std"]
                },
                recommended_action="Review event context; unusual deviation from normal pattern"
            ))
        
        return anomalies
    
    def analyze_batch(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze a batch of events and return summary statistics.
        
        Args:
            events: List of event dictionaries
            
        Returns:
            Dictionary with analysis results
        """
        all_anomalies = []
        
        for event in events:
            anomalies = self.detect_anomalies(event)
            all_anomalies.extend(anomalies)
        
        # Aggregate statistics
        anomaly_counts = {}
        severity_counts = {}
        bin_anomaly_counts = {}
        
        for anomaly in all_anomalies:
            # Count by type
            atype = anomaly.anomaly_type.value
            anomaly_counts[atype] = anomaly_counts.get(atype, 0) + 1
            
            # Count by severity
            sev = anomaly.severity.value
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
            
            # Count by bin
            bid = anomaly.bin_id
            bin_anomaly_counts[bid] = bin_anomaly_counts.get(bid, 0) + 1
        
        return {
            "total_events": len(events),
            "total_anomalies": len(all_anomalies),
            "anomaly_rate": len(all_anomalies) / len(events) if events else 0,
            "anomaly_counts_by_type": anomaly_counts,
            "anomaly_counts_by_severity": severity_counts,
            "anomaly_counts_by_bin": bin_anomaly_counts,
            "anomalies": [a.to_dict() for a in all_anomalies],
            "high_risk_bins": [
                bid for bid, count in bin_anomaly_counts.items() 
                if count >= 3
            ]
        }
    
    def get_bin_health_score(self, bin_id: str) -> Dict[str, Any]:
        """
        Calculate health score for a bin based on recent anomalies.
        
        Returns:
            Dictionary with health score and details
        """
        if bin_id not in self.bin_trackers:
            return {"bin_id": bin_id, "health_score": 100, "status": "unknown"}
        
        tracker = self.bin_trackers[bin_id]
        
        # Get recent anomalies for this bin
        recent_anomalies = [
            a for a in self.anomaly_history[-100:]
            if a.bin_id == bin_id
        ]
        
        # Calculate health score (100 = perfect, 0 = critical)
        score = 100
        
        for anomaly in recent_anomalies:
            if anomaly.severity == SeverityLevel.CRITICAL:
                score -= 25
            elif anomaly.severity == SeverityLevel.HIGH:
                score -= 15
            elif anomaly.severity == SeverityLevel.MEDIUM:
                score -= 8
            elif anomaly.severity == SeverityLevel.LOW:
                score -= 3
        
        score = max(0, score)
        
        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 60:
            status = "warning"
        elif score >= 40:
            status = "degraded"
        else:
            status = "critical"
        
        return {
            "bin_id": bin_id,
            "health_score": score,
            "status": status,
            "recent_anomaly_count": len(recent_anomalies),
            "fill_statistics": tracker.get_fill_statistics(),
            "event_rate": tracker.get_event_rate(24)
        }
    
    def export_anomalies(self, filepath: str, format: str = "json"):
        """Export anomaly history to file."""
        anomalies_data = [a.to_dict() for a in self.anomaly_history]
        
        if format == "json":
            with open(filepath, 'w') as f:
                json.dump(anomalies_data, f, indent=2, default=str)
        elif format == "csv":
            import csv
            if anomalies_data:
                with open(filepath, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=anomalies_data[0].keys())
                    writer.writeheader()
                    for row in anomalies_data:
                        # Flatten details dict for CSV
                        row_flat = {k: str(v) if isinstance(v, dict) else v 
                                   for k, v in row.items()}
                        writer.writerow(row_flat)
        
        print(f"Exported {len(anomalies_data)} anomalies to {filepath}")


def create_test_events() -> List[Dict[str, Any]]:
    """Create test events demonstrating various anomaly types."""
    base_time = datetime.now() - timedelta(hours=24)
    events = []
    
    # Normal events
    for i in range(20):
        events.append({
            "bin_id": "BIN_001",
            "timestamp": base_time + timedelta(hours=i * 0.5),
            "fill_level": 30 + i * 2 + np.random.normal(0, 1),
            "image_class": "plastic",
            "image_confidence": 0.85 + np.random.normal(0, 0.05),
            "audio_class": "plastic",
            "audio_confidence": 0.80 + np.random.normal(0, 0.05)
        })
    
    # Illegal dumping event (sudden jump)
    events.append({
        "bin_id": "BIN_001",
        "timestamp": base_time + timedelta(hours=10.5),
        "fill_level": 95,  # Sudden jump from ~50 to 95
        "image_class": "trash",
        "image_confidence": 0.65,
        "audio_class": "plastic",
        "audio_confidence": 0.70
    })
    
    # Sensor malfunction (impossible value)
    events.append({
        "bin_id": "BIN_002",
        "timestamp": base_time + timedelta(hours=5),
        "fill_level": 120,  # Impossible value
        "image_class": "metal",
        "image_confidence": 0.90,
        "audio_class": "metal",
        "audio_confidence": 0.85
    })
    
    # Audio-image mismatch
    events.append({
        "bin_id": "BIN_003",
        "timestamp": base_time + timedelta(hours=8),
        "fill_level": 45,
        "image_class": "glass",  # Glass seen
        "image_confidence": 0.92,
        "audio_class": "plastic",  # But sounds like plastic - suspicious
        "audio_confidence": 0.88
    })
    
    # Low confidence event
    events.append({
        "bin_id": "BIN_004",
        "timestamp": base_time + timedelta(hours=12),
        "fill_level": 55,
        "image_class": "organic",
        "image_confidence": 0.15,  # Very low confidence
        "audio_class": "organic",
        "audio_confidence": 0.20
    })
    
    # Night-time activity
    events.append({
        "bin_id": "BIN_005",
        "timestamp": base_time.replace(hour=2, minute=30),  # 2:30 AM
        "fill_level": 60,
        "image_class": "plastic",
        "image_confidence": 0.75,
        "audio_class": "plastic",
        "audio_confidence": 0.70
    })
    
    # Stuck sensor simulation (BIN_006)
    for i in range(15):
        events.append({
            "bin_id": "BIN_006",
            "timestamp": base_time + timedelta(hours=i * 0.3),
            "fill_level": 42.5,  # Same reading repeatedly
            "image_class": "metal",
            "image_confidence": 0.80,
            "audio_class": "metal",
            "audio_confidence": 0.75
        })
    
    return events


def demo_anomaly_detection():
    """Demonstrate the anomaly detection system."""
    print("=" * 60)
    print("ANOMALY DETECTION SYSTEM DEMO")
    print("=" * 60)
    print()
    
    # Initialize detector
    config = AnomalyDetectorConfig(
        fill_jump_threshold=15.0,
        fill_jump_critical=30.0,
        min_confidence_threshold=0.3,
        night_hours=(23, 5)
    )
    detector = AnomalyDetector(config)
    
    print("Configuration:")
    print(f"  Fill jump threshold: {config.fill_jump_threshold}%")
    print(f"  Critical jump threshold: {config.fill_jump_critical}%")
    print(f"  Confidence threshold: {config.min_confidence_threshold}")
    print(f"  Night hours: {config.night_hours[0]}:00 - {config.night_hours[1]}:00")
    print()
    
    # Create test events
    print("Generating test events...")
    events = create_test_events()
    print(f"Created {len(events)} test events")
    print()
    
    # Analyze batch
    print("=" * 60)
    print("BATCH ANALYSIS")
    print("=" * 60)
    results = detector.analyze_batch(events)
    
    print(f"\nTotal events analyzed: {results['total_events']}")
    print(f"Total anomalies detected: {results['total_anomalies']}")
    print(f"Anomaly rate: {results['anomaly_rate']:.1%}")
    print()
    
    print("Anomalies by Type:")
    for atype, count in sorted(results['anomaly_counts_by_type'].items()):
        print(f"  {atype}: {count}")
    print()
    
    print("Anomalies by Severity:")
    for severity, count in sorted(results['anomaly_counts_by_severity'].items()):
        print(f"  {severity}: {count}")
    print()
    
    if results['high_risk_bins']:
        print(f"High Risk Bins: {', '.join(results['high_risk_bins'])}")
    print()
    
    # Display detailed anomalies
    print("=" * 60)
    print("DETECTED ANOMALIES (Detailed)")
    print("=" * 60)
    
    for i, anomaly in enumerate(results['anomalies'], 1):
        print(f"\n[{i}] {anomaly['anomaly_type'].upper()}")
        print(f"    Severity: {anomaly['severity']}")
        print(f"    Confidence: {anomaly['confidence']:.1%}")
        print(f"    Bin: {anomaly['bin_id']}")
        print(f"    Time: {anomaly['timestamp']}")
        print(f"    Description: {anomaly['description']}")
        print(f"    Action: {anomaly['recommended_action']}")
    
    # Get bin health scores
    print()
    print("=" * 60)
    print("BIN HEALTH SCORES")
    print("=" * 60)
    
    bin_ids = set(e['bin_id'] for e in events)
    for bin_id in sorted(bin_ids):
        health = detector.get_bin_health_score(bin_id)
        status_emoji = {
            "healthy": "✓",
            "warning": "⚠",
            "degraded": "⚡",
            "critical": "✗",
            "unknown": "?"
        }.get(health['status'], "?")
        
        print(f"\n  {bin_id}:")
        print(f"    Health Score: {health['health_score']}/100 {status_emoji} ({health['status']})")
        print(f"    Recent Anomalies: {health['recent_anomaly_count']}")
        if health.get('fill_statistics'):
            stats = health['fill_statistics']
            print(f"    Fill Level: {stats['mean']:.1f}% (±{stats['std']:.1f})")
    
    # Export anomalies
    os.makedirs("data", exist_ok=True)
    detector.export_anomalies("data/detected_anomalies.json", format="json")
    print()
    print(f"\nAnomalies exported to: data/detected_anomalies.json")
    
    # Real data analysis
    print()
    print("=" * 60)
    print("ANALYZING REAL BIN DATA")
    print("=" * 60)
    
    if os.path.exists("smart_bin_events.csv"):
        df = pd.read_csv("smart_bin_events.csv")
        print(f"\nLoaded {len(df)} events from smart_bin_events.csv")
        
        # Convert to event format
        real_events = []
        for _, row in df.iterrows():
            real_events.append({
                "bin_id": row.get("bin_id", "unknown"),
                "timestamp": row.get("timestamp"),
                "fill_level": row.get("fill_level", 0),
                "image_class": row.get("waste_type"),
                "image_confidence": np.random.uniform(0.7, 0.95),  # Simulated
                "audio_class": row.get("waste_type"),
                "audio_confidence": np.random.uniform(0.65, 0.90)  # Simulated
            })
        
        # Create new detector for real data
        real_detector = AnomalyDetector(config)
        real_results = real_detector.analyze_batch(real_events)
        
        print(f"\nReal Data Analysis:")
        print(f"  Events: {real_results['total_events']}")
        print(f"  Anomalies: {real_results['total_anomalies']}")
        print(f"  Anomaly Rate: {real_results['anomaly_rate']:.2%}")
        
        print("\n  By Type:")
        for atype, count in sorted(real_results['anomaly_counts_by_type'].items()):
            print(f"    {atype}: {count}")
        
        print("\n  By Severity:")
        for severity, count in sorted(real_results['anomaly_counts_by_severity'].items()):
            print(f"    {severity}: {count}")
        
        # Export real data anomalies
        real_detector.export_anomalies("data/real_data_anomalies.json", format="json")
        print(f"\n  Exported to: data/real_data_anomalies.json")
    
    print()
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    demo_anomaly_detection()
