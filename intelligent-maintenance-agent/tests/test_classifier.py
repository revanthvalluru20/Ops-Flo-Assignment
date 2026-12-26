"""Automated tests for rule-based classification and priority assignment."""

from __future__ import annotations

import pytest

from classifier import (
    LLMNotConfiguredError,
    PlaceholderLLMClassifier,
    assign_priority,
    classify_category,
    classify_complaint,
    get_classifier,
)


@pytest.mark.parametrize(
    ("complaint", "expected_category", "expected_priority"),
    [
        # Normal scenarios from Assessment / Task specification
        (
            "The electrical wiring is damaged and sparks are visible.",
            "Electrical",
            "High",
        ),
        (
            "The conveyor belt is producing unusual noise.",
            "Mechanical",
            "Medium",
        ),
        (
            "The temperature sensor is not displaying readings.",
            "Sensor",
            "Medium",
        ),
        (
            "The machine has stopped due to severe overheating.",
            "Unknown",
            "High",
        ),
        (
            "Something is wrong with the machine.",
            "Unknown",
            "Low",
        ),
        (
            "The bearing is vibrating excessively.",
            "Mechanical",
            "Medium",
        ),
        (
            "The pressure sensor readings are fluctuating.",
            "Sensor",
            "Medium",
        ),
        # Additional normal coverage across synonyms
        (
            "Short circuit detected in the main power supply panel.",
            "Electrical",
            "High",
        ),
        (
            "The voltage is dropping intermittently on line 2.",
            "Electrical",
            "Medium",
        ),
        (
            "Hydraulic oil is leaking from the gearbox seal.",
            "Mechanical",
            "Medium",
        ),
        (
            "The temperature sensor is out of calibration.",
            "Sensor",
            "Medium",
        ),
        (
            "Motor wiring is damaged.",
            "Electrical",
            "High",
        ),
    ],
)
def test_classification_and_priority_normal_cases(
    complaint: str,
    expected_category: str,
    expected_priority: str,
) -> None:
    result = classify_complaint(complaint)
    assert result.category == expected_category
    assert result.priority == expected_priority
    assert result.provider == "rule_based"
    assert result.explanation


def test_bare_motor_does_not_default_to_electrical() -> None:
    decision_overheat = classify_category("The motor is overheating and producing a burning smell.")
    assert decision_overheat.category == "Unknown"
    assert assign_priority("The motor is overheating and producing a burning smell.").priority == "High"

    decision_shaft = classify_category("The motor shaft is bent and rubbing.")
    assert decision_shaft.category == "Mechanical"

    decision_sensor = classify_category("The motor speed sensor is unresponsive.")
    assert decision_sensor.category == "Sensor"


def test_compound_sensor_terms_do_not_conflict_with_other_categories() -> None:
    vibration_sensor = classify_complaint("The vibration sensor is giving erratic readings.")
    assert vibration_sensor.category == "Sensor"
    assert vibration_sensor.priority == "Medium"
    assert "vibration" not in vibration_sensor.priority_decision.reason.lower()

    vibration_sensor_obs = classify_complaint("Please inspect the vibration sensor.")
    assert vibration_sensor_obs.category == "Sensor"
    assert vibration_sensor_obs.priority == "Low"

    voltage_sensor = classify_complaint("The voltage sensor needs calibration.")
    assert voltage_sensor.category == "Sensor"
    assert voltage_sensor.priority == "Medium"

    smoke_detector = classify_complaint("The smoke detector sensor is not responding.")
    assert smoke_detector.category == "Sensor"
    assert smoke_detector.priority == "Medium"


def test_sensor_stopped_responding_is_medium_not_high() -> None:
    result = classify_complaint("The temperature sensor stopped responding.")
    assert result.category == "Sensor"
    assert result.priority == "Medium"


def test_low_priority_minor_observations_and_safety_precedence() -> None:
    minor_noise = classify_complaint("Minor rattling noise from the conveyor belt cover during startup.")
    assert minor_noise.category == "Mechanical"
    assert minor_noise.priority == "Low"

    routine_cal = classify_complaint("Routine calibration check requested for the pressure sensor.")
    assert routine_cal.category == "Sensor"
    assert routine_cal.priority == "Low"

    minor_smoke = classify_complaint("Minor smoke visible near the power supply.")
    assert minor_smoke.category == "Electrical"
    assert minor_smoke.priority == "High"

    minor_sensor_broken = classify_complaint(
        "Minor issue with the temperature sensor: it is not displaying readings."
    )
    assert minor_sensor_broken.category == "Sensor"
    assert minor_sensor_broken.priority == "Medium"


def test_ambiguous_multi_fault_complaints_return_unknown() -> None:
    conflict = classify_complaint("The conveyor belt is jammed and the electrical wiring is damaged.")
    assert conflict.category == "Unknown"
    assert conflict.category_decision.is_ambiguous is True
    assert conflict.priority == "High"

    tie = classify_complaint("The temperature sensor is faulty and the oil leak continues.")
    assert tie.category == "Unknown"
    assert tie.category_decision.is_ambiguous is True
    assert tie.priority == "Medium"

    broken_sensor = classify_complaint("The pressure sensor is broken.")
    assert broken_sensor.category == "Sensor"
    assert broken_sensor.priority == "Medium"
    assert broken_sensor.category_decision.scores["Mechanical"] == 0


def test_negation_prevents_false_high_priority_hazards() -> None:
    result = classify_complaint("There is no smoke or sparks, just minor vibration in the conveyor.")
    assert result.category == "Mechanical"
    assert result.priority == "Low"


def test_empty_complaint_raises_value_error() -> None:
    with pytest.raises(ValueError):
        classify_complaint("   ")


def test_llm_backend_placeholder_raises_explicit_error() -> None:
    classifier = get_classifier("llm")
    assert isinstance(classifier, PlaceholderLLMClassifier)
    with pytest.raises(LLMNotConfiguredError):
        classifier.classify("The conveyor belt is jammed.")


def test_unsupported_backend_raises_value_error() -> None:
    with pytest.raises(ValueError):
        get_classifier("unknown_backend")


def test_substring_boundaries_avoid_false_positives() -> None:
    # "search" contains "arc", "wireless" contains "wire", "confuse" contains "fuse"
    result = classify_complaint("Please search the wireless unit logs; the note may confuse operators.")
    assert result.category == "Unknown"
    assert result.priority == "Low"
