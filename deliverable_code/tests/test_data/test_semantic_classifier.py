import pytest
from casas_ssm.data.semantic_classifier import SemanticSensorClassifier

@pytest.mark.parametrize("sensor_id, expected_type, min_confidence", [
    # explicit keywords
    ("KitchenADoor", "Door", 1.0),
    ("BedroomABed", "Item", 0.9),
    ("LivingRoomAMotion", "Motion", 1.0),
    ("BathroomASink", "Item", 0.9),
    ("MainDoor", "Door", 1.0),
    
    # short codes
    ("M001", "Motion", 0.9),
    ("D012", "Door", 0.9),
    ("I005", "Item", 0.9),
    ("T101", "Temperature", 0.9),
    
    # edge cases / precedence
    ("BedMotion", "Motion", 1.0), # Contains 'bed' (Item) and 'motion' (Motion) -> Motion wins
    ("CabinetDoor", "Door", 1.0), # Contains 'cabinet' (Door) and 'door' (Door) -> Door
    
    # unknown
    ("X999", "Unknown", 0.0),
    ("", "Unknown", 0.0),
    (None, "Unknown", 0.0),
])
def test_classify_sensor(sensor_id, expected_type, min_confidence):
    stype, conf = SemanticSensorClassifier.classify(sensor_id)
    assert stype == expected_type
    assert conf >= min_confidence

def test_get_type_helper():
    assert SemanticSensorClassifier.get_type("M001") == "Motion"
