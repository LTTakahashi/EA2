"""
Semantic Sensor Classifier for CASAS datasets.

Identifies sensor types (Motion, Door, Item, etc.) from sensor IDs
using regex patterns and naming conventions.
"""

import re
from typing import Optional, Dict, Tuple

class SemanticSensorClassifier:
    """
    Classifies CASAS sensors into semantic types based on naming conventions.
    
    Supported Types:
    - Motion (M)
    - Door (D)
    - Item (I)
    - Temperature (T)
    - Light (L)
    - Other (Unknown)
    
    Naming Conventions Handled:
    1. Standard: [Room][Zone][Type] (e.g., "BedroomABed", "KitchenADoor")
    2. Short: [Type][Number] (e.g., "M001", "D002")
    3. Explicit: Contains type keyword (e.g., "MainDoor", "BedMotion")
    """
    
    # Priority 1: Explicit Keywords (Case-insensitive)
    # Maps keyword -> (Type, Confidence)
    KEYWORDS = {
        'motion': ('Motion', 1.0),
        'door': ('Door', 1.0),
        'item': ('Item', 1.0),
        'temp': ('Temperature', 1.0),
        'light': ('Light', 1.0),
        'bed': ('Item', 0.9),      # Bed is usually an item/pressure sensor
        'chair': ('Item', 0.9),    # Chair is usually an item/pressure sensor
        'sofa': ('Item', 0.9),
        'toilet': ('Item', 0.9),
        'sink': ('Item', 0.9),
        'fridge': ('Item', 0.9),
        'refrigerator': ('Item', 0.9),
        'stove': ('Item', 0.9),
        'microwave': ('Item', 0.9),
        'cabinet': ('Door', 0.8),  # Cabinets are often door sensors
        'cupboard': ('Door', 0.8),
    }
    
    # Priority 2: Prefix-based (Short codes)
    # Maps prefix -> Type
    PREFIXES = {
        'M': 'Motion',
        'D': 'Door',
        'I': 'Item',
        'T': 'Temperature',
        'L': 'Light',
        'A': 'Area', # Sometimes Area/Motion
    }

    @classmethod
    def classify(cls, sensor_id: str) -> Tuple[str, float]:
        """
        Classify a single sensor ID.
        
        Parameters
        ----------
        sensor_id : str
            The sensor name/ID (e.g., "M001", "KitchenADoor")
            
        Returns
        -------
        Tuple[str, float]
            (SensorType, ConfidenceScore)
            Confidence is 0.0 to 1.0.
        """
        if not sensor_id or not isinstance(sensor_id, str):
            return "Unknown", 0.0
            
        clean_id = sensor_id.strip()
        lower_id = clean_id.lower()
        
        # Strategy 1: Keyword Search (High Confidence)
        # Check for explicit type names in the string
        best_match = None
        best_conf = 0.0
        
        for keyword, (stype, conf) in cls.KEYWORDS.items():
            if keyword in lower_id:
                # Prefer longer matches (e.g., "Bedroom" vs "Bed")? 
                # Actually, "Bed" is item, "Bedroom" is room. 
                # "BedroomABed" -> contains "bed" -> Item. Correct.
                # "BedroomAMotion" -> contains "motion" -> Motion. Correct.
                
                # If multiple match, take the one that appears later? 
                # Usually type is at the end.
                if conf > best_conf:
                    best_match = stype
                    best_conf = conf
        
        if best_match:
            # Refinement: If it contains "Motion" it's Motion, even if it says "Bed" (e.g. "BedMotion")
            if "motion" in lower_id:
                return "Motion", 1.0
            return best_match, best_conf

        # Strategy 2: Regex Patterns (Medium Confidence)
        # Pattern: [Room][Zone][Type] where Type is capitalized at end
        # e.g. "KitchenADoor" -> ends in "Door"
        # This is hard to regex perfectly without a dictionary of types, 
        # but we can look for common suffixes.
        
        # Strategy 3: Prefix Codes (Standard CASAS)
        # M001, D002, etc.
        # Must be [Letter][Digits]
        if re.match(r'^[A-Z]\d+$', clean_id):
            prefix = clean_id[0]
            if prefix in cls.PREFIXES:
                return cls.PREFIXES[prefix], 0.9
                
        # Strategy 4: Just Prefix (Low Confidence)
        # "MA", "DA" etc.
        if clean_id[0] in cls.PREFIXES:
             return cls.PREFIXES[clean_id[0]], 0.5

        return "Unknown", 0.0

    @classmethod
    def get_type(cls, sensor_id: str) -> str:
        """Helper to get just the type string."""
        return cls.classify(sensor_id)[0]
