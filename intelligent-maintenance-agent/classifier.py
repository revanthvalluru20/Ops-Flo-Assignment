"""Rule-based maintenance complaint classifier and modular provider interface.

This baseline uses transparent, deterministic regular-expression rules so the
application works offline without requiring an LLM API key. Category logic and
priority logic are intentionally separated and return structured rationales.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Pattern

from models import Category, Priority

# Minimum weighted score required before committing to a non-Unknown category.
MIN_CATEGORY_SCORE = 2

# If a competing category also reaches MIN_CATEGORY_SCORE and is more than half
# as strong as the leading category, treat the complaint as ambiguous (Unknown).
AMBIGUITY_RATIO_THRESHOLD = 0.5


@dataclass(frozen=True)
class WeightedRule:
    """A compiled word-boundary regex rule with label and evidence weight."""

    label: str
    pattern: Pattern[str]
    weight: int = 1
    check_negation: bool = False


@dataclass(frozen=True)
class CategoryDecision:
    """Detailed result produced by the category classification engine."""

    category: Category
    scores: dict[str, int]
    matched_signals: dict[str, list[str]]
    is_ambiguous: bool
    reason: str


@dataclass(frozen=True)
class PriorityDecision:
    """Detailed result produced by the priority assignment engine."""

    priority: Priority
    matched_signals: list[str]
    reason: str


@dataclass(frozen=True)
class ClassificationResult:
    """Combined output of category classification and priority assignment."""

    category: Category
    priority: Priority
    category_decision: CategoryDecision
    priority_decision: PriorityDecision
    provider: str = "rule_based"
    explanation: str = field(init=False)

    def __post_init__(self) -> None:
        combined = f"Category ({self.category}): {self.category_decision.reason} Priority ({self.priority}): {self.priority_decision.reason}"
        object.__setattr__(self, "explanation", combined)


def _compile_rule(
    label: str,
    regex: str,
    weight: int = 1,
    *,
    check_negation: bool = False,
) -> WeightedRule:
    """Compile a case-insensitive regex rule."""
    return WeightedRule(
        label=label,
        pattern=re.compile(regex, flags=re.IGNORECASE),
        weight=weight,
        check_negation=check_negation,
    )


# Compound terms that contain words shared with other categories or hazards.
# Masking them prevents false positives such as:
# - "vibration sensor" counting as Mechanical vibration
# - "voltage sensor" counting as Electrical voltage
# - "smoke detector" triggering a High-priority fire hazard
# - "spark plug" triggering an Electrical spark hazard
_COMPOUND_SENSOR_PATTERNS: tuple[WeightedRule, ...] = (
    _compile_rule(
        "qualified sensor",
        r"\b(?:(?:bearing|motor|oil|hydraulic|air|water|coolant|gearbox|shaft|"
        r"conveyor|pump|line|exhaust|ambient|room|tank|pipe|boiler|furnace)\s+)?"
        r"(?:temperature|temp|pressure|vibration|speed|rpm|flow|level|torque|"
        r"position|proximity|optical|photoelectric|humidity|moisture|voltage|"
        r"current|power|gas|smoke|heat|flame|thermal|acoustic|ultrasonic|"
        r"magnetic|inductive|capacitive|oxygen|ph|co2|carbon\s+monoxide)\s+"
        r"(?:sensors?|gauges?|transducers?|probes?|detectors?|meters?|transmitters?|"
        r"monitors?|switches?)\b",
        weight=3,
    ),
    _compile_rule(
        "oil/fluid level sensor",
        r"\b(?:oil|fluid|water|coolant|fuel|tank|hydraulic)\s+level\s+"
        r"(?:sensors?|indicators?|switches?|gauges?|probes?|transmitters?)\b",
        weight=3,
    ),
    _compile_rule(
        "sensor stopped reporting",
        r"\b(?:sensors?|gauges?|transducers?|probes?|detectors?|meters?|transmitters?|"
        r"displays?|readouts?)\s+(?:has\s+|have\s+|is\s+)?stopped\s+"
        r"(?:working|responding|displaying|reporting|sending|reading|updating|recording)\b",
        weight=3,
    ),
)

_SAFE_NON_HAZARD_MASKS: tuple[Pattern[str], ...] = (
    re.compile(r"\bspark\s+plugs?\b", flags=re.IGNORECASE),
    re.compile(
        r"\b(?:smoke|fire|gas|heat|flame|leak)\s+"
        r"(?:detectors?|alarms?|sensors?)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\bfire\s+(?:extinguishers?|doors?|exits?|drills?|hydrants?)\b", re.I),
    re.compile(r"\bshock\s+absorbers?\b", flags=re.IGNORECASE),
    re.compile(r"\belectrical\s+noises?\b", flags=re.IGNORECASE),
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:no|not|without|never|neither|nor|zero|free\s+of|absent|none)"
    r"(?:\s+(?:any|visible|signs?\s+of|active|actual|detected|found|present|"
    r"serious|severe|major|further|\w+\s+(?:or|nor)))?\s+)$",
    flags=re.IGNORECASE,
)

# Phrases that are already negative fault statements (never suppress them).
_NEGATIVE_FAULT_PHRASE_RE = re.compile(
    r"\bno\s+(?:power|electricity|voltage|signal|readings?|measurements?|output|"
    r"data|response|lubrication|oil|coolant|flow)\b|"
    r"\bnot\s+(?:working|running|starting|responding|displaying|reporting|"
    r"sending|updating|reading|moving|turning|spinning|rotating|heating|"
    r"cooling|functioning|operating|powering)\b",
    flags=re.IGNORECASE,
)

# Category rules ordered longest/most specific first within each category.
# IMPORTANT: Bare "motor" is intentionally excluded from Electrical rules.
CATEGORY_RULES: dict[str, tuple[WeightedRule, ...]] = {
    "Electrical": (
        _compile_rule(
            "electrical wiring",
            r"\belectrical\s+(?:wiring|wires?|cables?|circuits?|panels?|faults?|"
            r"connections?|harness(?:es)?|boards?|components?|systems?|boxes?|"
            r"shorts?|burns?|damage|sparks?|arcs?|shocks?|hazards?|failures?)\b",
            weight=3,
            check_negation=True,
        ),
        _compile_rule(
            "short circuit",
            r"\bshort[\s-]+circuit(?:ed|ing|s)?\b",
            weight=3,
            check_negation=True,
        ),
        _compile_rule(
            "power supply fault",
            r"\bpower\s+(?:supply|supplies|outages?|loss|failures?|drops?|surges?|"
            r"cables?|cords?|lines?|strips?|boards?|packs?|units?|distribution|"
            r"source|interruptions?|trips?)\b",
            weight=3,
        ),
        _compile_rule(
            "circuit breaker",
            r"\b(?:circuit\s+breakers?|breakers?\s+(?:tripped|tripping|trips?|"
            r"blown|faulty|damaged|keeps?\s+tripping)|tripped\s+(?:breaker|circuit|rcd|gfci)|"
            r"blown\s+fuse|fuse\s+(?:blown|blew|burned|burnt|fault)|ground\s+fault|"
            r"earth\s+fault|power\s+tripped)\b",
            weight=3,
        ),
        _compile_rule(
            "voltage issue",
            r"\b(?:high|low|unstable|fluctuating|excessive|over|under|zero|no|"
            r"drop(?:ping)?\s+in)?\s*voltage(?:\s+(?:spike|drop|surge|fluctuation|"
            r"problem|issue|fault|irregularity))?\b",
            weight=3,
        ),
        _compile_rule(
            "electrical sparks/arcing",
            r"\b(?:sparks?|sparking|arc(?:s|ing)?|arc\s+flash|electric(?:al)?\s+shock|"
            r"electrocution|live\s+wires?|exposed\s+wir(?:e|es|ing)|frayed\s+wir(?:e|es|ing)|"
            r"burnt?\s+insulation|melted\s+insulation|charred\s+wir(?:e|es|ing))\b",
            weight=3,
            check_negation=True,
        ),
        _compile_rule(
            "damaged circuit",
            r"\b(?:damaged|burnt?|burned|faulty|open|broken|fried|corroded|loose)\s+"
            r"(?:circuits?|wiring|wires?|cables?|terminals?|connectors?|switches?|"
            r"sockets?|outlets?|plugs?|relays?|contactors?|pcbs?|windings?)\b",
            weight=3,
        ),
        _compile_rule(
            "no power",
            r"\b(?:no\s+(?:power|electricity)|loss\s+of\s+power|power\s+cut|"
            r"blackout|won'?t\s+power\s+on|not\s+powering\s+on|dead\s+outlet)\b",
            weight=3,
        ),
        _compile_rule(
            "wiring/cable",
            r"\b(?:wiring|wires?|cables?|harness(?:es)?|insulation|windings?|"
            r"busbars?|circuitry|circuits?|pcbs?|circuit\s+boards?)\b",
            weight=2,
        ),
        _compile_rule(
            "electrical component",
            r"\b(?:breakers?|fuses?|transformers?|inverters?|rectifiers?|capacitors?|"
            r"resistors?|relays?|contactors?|switchgears?|alternators?|batter(?:y|ies)|"
            r"chargers?|control\s+panels?|junction\s+boxes?|outlets?|sockets?|plugs?|"
            r"unplugged|terminals?|solenoids?|starters?|psus?|amperage|current\s+draw|"
            r"current\s+spike|electrical)\b",
            weight=2,
        ),
        _compile_rule(
            "flickering/power symptom",
            r"\b(?:flicker(?:s|ing)?|brownout|surge|buzzing|humming)\b",
            weight=1,
        ),
    ),
    "Mechanical": (
        _compile_rule(
            "conveyor belt",
            r"\bconveyor\s+(?:belts?|lines?|rollers?|chains?|tracks?|systems?)\b",
            weight=3,
        ),
        _compile_rule(
            "mechanical vibration/noise",
            r"\bmechanical\s+(?:vibration|vibrations|noise|noises|breakdown|"
            r"failure|fault|damage|jam|wear|issue|shock|stress|play|binding)\b",
            weight=3,
        ),
        _compile_rule(
            "physical leakage",
            r"\b(?:oil|fluid|hydraulic|coolant|lubricant|grease|water|fuel|steam|"
            r"air|refrigerant|liquid|physical)\s+(?:leak(?:s|ed|ing|age)?|seep(?:s|ing|age)?|"
            r"drip(?:s|ping)?|spill(?:s|ing|age)?)\b",
            weight=3,
            check_negation=True,
        ),
        _compile_rule(
            "bearing/gear/shaft fault",
            r"\b(?:ball\s+bearings?|roller\s+bearings?|thrust\s+bearings?|bearings?|"
            r"gearboxes?|gears?|drive\s+shafts?|shafts?|axles?|spindles?|pulleys?|"
            r"sprockets?|couplings?|impellers?|flywheels?|crankshafts?|camshafts?|"
            r"pistons?|cylinders?|rotors?|actuators?|compressors?|valves?|gaskets?|"
            r"o[\s-]+rings?|seals?|chains?|belts?|conveyors?|rollers?|bushings?|springs?|"
            r"clutches?|brakes?|nozzles?|hoses?|pipes?|pipelines?|hydraulics?|pneumatics?|"
            r"fan\s+blades?|blades?|chutes?|hoppers?|augers?|screws?|fasteners?|bolts?|"
            r"brackets?|frames?|housings?|casings?|mounts?|hinges?|latches?)\b",
            weight=2,
        ),
        _compile_rule(
            "vibration symptom",
            r"\b(?:vibrat(?:e|es|ed|ing|ion|ions)|shak(?:e|es|ing)|wobbl(?:e|es|ing|y)|"
            r"oscillat(?:e|es|ing|ion)|shudder(?:s|ing)?|misalign(?:ed|ment)?|"
            r"out\s+of\s+alignment|unbalanced|imbalance)\b",
            weight=2,
            check_negation=True,
        ),
        _compile_rule(
            "mechanical noise",
            r"\b(?:grinding|rattl(?:e|es|ing)|squeal(?:s|ing)?|squeak(?:s|ing)?|"
            r"knock(?:s|ing)?|clank(?:s|ing)?|screech(?:es|ing)?|scraping|banging|"
            r"thump(?:s|ing)?|clatter(?:s|ing)?|rubbing|friction)\b",
            weight=2,
            check_negation=True,
        ),
        _compile_rule(
            "physical leak/jam/wear",
            r"\b(?:leak(?:s|ed|ing|age)?|seep(?:s|ing|age)?|drip(?:s|ping)?|"
            r"jam(?:s|med|ming)?|seiz(?:e|ed|ing)|stuck|slipping|lubrication|"
            r"lubricat(?:e|ed|ing)|unlubricated|grease|dry\s+running|"
            r"cracked|bent|sheared|snapped|torn|frayed|dented|corroded|rusted|"
            r"worn(?:\s+out)?|wear\s+and\s+tear|fractured|broken\s+tooth|teeth\s+stripped)\b",
            weight=2,
            check_negation=True,
        ),
        _compile_rule(
            "weak mechanical cue",
            r"\b(?:loose|tight|stiff|noisy|noise|noises|mechanical|pump)\b",
            weight=1,
        ),
    ),
    "Sensor": (
        _compile_rule(
            "sensor calibration",
            r"\b(?:sensor\s+calibration|calibration\s+(?:drift|error|issue|problem|"
            r"required|needed|failure|fault)|out\s+of\s+calibration|miscalibrat(?:ed|ion)|"
            r"uncalibrated|recalibrat(?:e|ed|ion|ing)|needs?\s+calibration|"
            r"calibrat(?:e|ed|ing|ion))\b",
            weight=3,
        ),
        _compile_rule(
            "faulty/missing readings",
            r"\b(?:faulty|erratic|fluctuating|inaccurate|incorrect|wrong|invalid|"
            r"false|noisy|unstable|drifting|corrupted|frozen|stuck|blank|zero|missing|"
            r"absen[ct]|dropped|no|stale|anomalous|abnormal|bad|erroneous|phantom|"
            r"spurious)\s+(?:sensor\s+)?(?:readings?|measurements?|values?|outputs?|"
            r"signals?|data|feedback|telemetry|indications?)\b",
            weight=3,
        ),
        _compile_rule(
            "missing/not displaying readings",
            r"\b(?:not\s+(?:displaying|showing|reporting|sending|recording|providing|"
            r"transmitting|returning|updating|registering|outputting)\s+"
            r"(?:any\s+|accurate\s+|valid\s+|live\s+|sensor\s+)?"
            r"(?:readings?|measurements?|values?|data|signals?|outputs?|telemetry)|"
            r"readings?\s+(?:are|is|keep|keeps)?\s*(?:fluctuating|erratic|missing|"
            r"frozen|stuck|drifting|inaccurate|incorrect|wrong|invalid|blank|zero|"
            r"jumping|spiking|dropping|unavailable|lost|absent|unreliable|delayed)|"
            r"measurements?\s+(?:are|is)?\s*(?:missing|erratic|fluctuating|wrong|"
            r"inaccurate|lost|unavailable|frozen|stuck|drifting)|"
            r"failed\s+to\s+read|unable\s+to\s+read|signal\s+(?:loss|lost|dropout|"
            r"dropped|failure|error)|blank\s+display|no\s+signal|no\s+feedback)\b",
            weight=3,
        ),
        _compile_rule(
            "sensor device",
            r"\b(?:sensors?|thermocouples?|thermistors?|rtds?|transducers?|"
            r"gauges?|probes?|flow[\s-]?meters?|tachometers?|encoders?|"
            r"accelerometers?|load\s+cells?|limit\s+switches?|transmitters?|"
            r"telemetry|pyrometers?|hygrometers?|barometers?|detectors?)\b",
            weight=2,
        ),
        _compile_rule(
            "sensor reading term",
            r"\b(?:readings?|measurements?|readouts?|setpoints?|drift(?:ing)?|"
            r"offline|unresponsive)\b",
            weight=1,
        ),
    ),
}

# Priority rules are intentionally separate from category classification rules.
HIGH_PRIORITY_RULES: tuple[WeightedRule, ...] = (
    _compile_rule(
        "equipment stopped / downtime",
        r"\b(?:(?:machine|equipment|unit|line|system|plant|conveyor|pump|press|"
        r"motor|compressor|generator|fan|engine|mill|kiln|oven|chiller|furnace|"
        r"assembly\s+line|production\s+line|production)\s+"
        r"(?:has\s+|have\s+|is\s+|was\s+|suddenly\s+|completely\s+|abruptly\s+)*"
        r"(?:stopped|halted|shut\s*down|stalled|died|frozen|ceased|locked\s+up|"
        r"seized|down|offline|out\s+of\s+service|failed|broken\s+down)|"
        r"stopped\s+working|not\s+working\s+at\s+all|complete(?:ly)?\s+(?:down|"
        r"stopped|shutdown|failure|breakdown|outage)|total\s+(?:failure|breakdown|"
        r"shutdown|loss)|emergency\s+stop|e-stop|shut\s*down|shutdown|"
        r"won'?t\s+start|will\s+not\s+start|cannot\s+start|failed\s+to\s+start|"
        r"cannot\s+operate|unable\s+to\s+operate|out\s+of\s+service|"
        r"major\s+(?:production\s+)?downtime|production\s+(?:halted|stopped|down)|"
        r"line\s+down|plant\s+down|no\s+power|power\s+outage|blackout|loss\s+of\s+power|"
        r"seized(?:\s+up)?|locked\s+up|completely\s+jammed)\b",
        check_negation=True,
    ),
    _compile_rule(
        "serious overheating",
        r"\b(?:overheat(?:s|ed|ing)?|severe\s+heat|excessive\s+heat|"
        r"extreme(?:ly)?\s+hot|dangerously\s+hot|red[\s-]hot|very\s+high\s+temp(?:erature)?|"
        r"critical\s+temp(?:erature)?|thermal\s+runaway|boiling\s+over|melt(?:ed|ing)|"
        r"charred|scorched)\b",
        check_negation=True,
    ),
    _compile_rule(
        "smoke, fire, or electrical hazard",
        r"\b(?:smoke|smoking|fire|flames?|burning(?:\s+smell)?|burnt?(?:\s+smell)?|"
        r"fumes?|explosion|exploded|burst|ruptured?|sparks?|sparking|arc(?:s|ing)?|"
        r"arc\s+flash|short[\s-]+circuit(?:ed|ing|s)?|electric(?:al)?\s+shock|"
        r"electrocution|live\s+wires?|exposed\s+wir(?:e|es|ing)|"
        r"frayed\s+wir(?:e|es|ing)|electrical\s+hazards?|damaged\s+(?:electrical\s+)?wir(?:e|es|ing)|"
        r"(?:electrical\s+)?wir(?:e|es|ing)\s+(?:is|are)\s+damaged|"
        r"damaged\s+circuits?|damaged\s+power\s+(?:cables?|cords?|lines?)|"
        r"gas\s+leak|chemical\s+leak|toxic\s+leak|flooding)\b",
        check_negation=True,
    ),
    _compile_rule(
        "dangerous operating condition",
        r"\b(?:danger(?:ous)?|hazard(?:ous)?|unsafe|safety\s+(?:risk|hazard|issue|concern)|"
        r"immediate\s+danger|catastrophic|emergency|critical\s+(?:condition|fault|failure|issue|error)|"
        r"severe\s+(?:fault|failure|damage|leak)|injury\s+risk|fire\s+risk|shock\s+risk)\b",
        check_negation=True,
    ),
)

# Explicit minor/non-critical qualifiers that map ordinary non-safety symptoms
# to Low priority (checked ONLY after High priority rules find no hazard).
LOW_PRIORITY_OVERRIDE_RULES: tuple[WeightedRule, ...] = (
    _compile_rule(
        "minor non-critical symptom",
        r"\b(?:minor|slight(?:ly)?|small|faint|light|mild|negligible|trivial|"
        r"tiny|cosmetic|superficial|occasional|rare|brief)\s+"
        r"(?:unusual\s+|intermittent\s+|mechanical\s+|background\s+|surface\s+|"
        r"oil\s+|water\s+|fluid\s+|coolant\s+|air\s+)*"
        r"(?:noises?|rattl(?:e|es|ing)|squeak(?:s|ing)?|squeal(?:s|ing)?|hum(?:s|ming)?|"
        r"buzz(?:es|ing)?|vibrations?|vibrating|shaking|wobbling|leaks?|leakage|drips?|"
        r"seepage|scratches?|dents?|rust|corrosion|wear|marks?|discoloration|play|"
        r"drift(?:ing)?|misalignment|abnormality|abnormalities|"
        r"irregularity|irregularities|observation|observations|delay|lag|fluctuation)\b",
    ),
    _compile_rule(
        "routine / non-critical maintenance",
        r"\b(?:routine|scheduled|preventive|preventative|periodic|regular|"
        r"non[\s-]+critical|low[\s-]+priority|cosmetic|when\s+convenient|"
        r"next\s+(?:scheduled\s+)?(?:maintenance|service|shutdown|inspection|window)|"
        r"no\s+(?:immediate\s+)?(?:safety|production|operational)\s+impact|"
        r"no\s+impact\s+on\s+(?:safety|production|operations)|"
        r"operating\s+normally|running\s+normally|readings?\s+(?:are|is)\s+normal|"
        r"calibration\s+check|visual\s+inspection|minor\s+maintenance|"
        r"small\s+abnormalit(?:y|ies))\b",
    ),
)

MEDIUM_PRIORITY_RULES: tuple[WeightedRule, ...] = (
    _compile_rule(
        "reduced efficiency / degraded performance",
        r"\b(?:reduced\s+(?:efficiency|output|speed|capacity|performance|flow|pressure)|"
        r"low\s+(?:efficiency|output|pressure|flow|performance)|"
        r"degraded|sluggish|slow(?:er|ing|ed\s+down)?|underperforming|"
        r"intermittent(?:ly)?|efficiency\s+drop|output\s+drop|capacity\s+drop|"
        r"running\s+hot|warm(?:er\s+than\s+normal)?|slipping|misalign(?:ed|ment)?|"
        r"partial(?:ly)?\s+(?:jammed|blocked|clogged)|clogged|blocked|worn(?:\s+out)?|"
        r"loose|needs?\s+(?:maintenance|repair|replacement|servicing|attention|lubrication|alignment))\b",
    ),
    _compile_rule(
        "unusual vibration or persistent noise",
        r"\b(?:unusual\s+(?:mechanical\s+)?(?:noise|noises|sound|sounds|vibration|vibrations)|"
        r"persistent\s+(?:noise|noises|sound|sounds|vibration|vibrations|hum|buzz|rattle|alarm)|"
        r"abnormal\s+(?:noise|noises|sound|sounds|vibration|vibrations)|"
        r"strange\s+(?:noise|noises|sound|sounds|vibration|vibrations)|"
        r"loud\s+(?:noise|noises|hum|buzz|grinding|rattle|knocking|banging)|"
        r"excessive\s+vibration|vibrat(?:e|es|ed|ing|ion|ions)|"
        r"grinding|rattl(?:e|es|ing)|squeal(?:s|ing)?|squeak(?:s|ing)?|"
        r"knock(?:s|ing)?|clank(?:s|ing)?|screech(?:es|ing)?|scraping|banging|"
        r"shaking|wobbling|shudder(?:s|ing)?|making\s+(?:a\s+)?(?:weird\s+|odd\s+|"
        r"unusual\s+|strange\s+|loud\s+|funny\s+)?(?:noise|noises|sound|sounds)|"
        r"noisy|flicker(?:s|ing)?)\b",
        check_negation=True,
    ),
    _compile_rule(
        "sensor malfunction or unresponsive",
        r"\b(?:sensors?|gauges?|transducers?|probes?|detectors?|meters?|transmitters?)"
        r".{0,40}?\b(?:malfunction(?:s|ed|ing)?|not\s+(?:responding|displaying|working|"
        r"reporting|sending|updating|reading|recording|showing)|stopped\s+(?:responding|"
        r"working|displaying|reporting|sending|reading|updating|recording)|"
        r"unresponsive|offline|faulty|erratic|fluctuating|inaccurate|incorrect|wrong|"
        r"drifting|drift|miscalibrat(?:ed|ion)|uncalibrated|out\s+of\s+calibration|"
        r"needs?\s+calibration|calibration|failed|failure|missing|broken|frozen|stuck|"
        r"blank|error|no\s+signal|dropout|intermittent)\b|"
        r"\b(?:not\s+(?:displaying|showing|reporting|sending|updating)\s+"
        r"(?:any\s+)?(?:readings?|measurements?|data|values?|signals?)|"
        r"(?:faulty|erratic|fluctuating|inaccurate|incorrect|wrong|missing|frozen|"
        r"stuck|drifting|invalid|blank|stale)\s+(?:sensor\s+)?"
        r"(?:readings?|measurements?|values?|signals?|data)|"
        r"readings?\s+(?:are|is)?\s*(?:fluctuating|erratic|missing|inaccurate|"
        r"incorrect|wrong|drifting|frozen|stuck|blank|zero|unreliable|jumping|spiking)|"
        r"out\s+of\s+calibration|needs?\s+calibration|miscalibrat(?:ed|ion)|"
        r"signal\s+(?:loss|lost|dropout))\b",
    ),
    _compile_rule(
        "non-emergency leak or voltage fluctuation",
        r"\b(?:leak(?:s|ed|ing|age)?|drip(?:s|ping)?|seep(?:s|ing|age)?|"
        r"voltage\s+(?:is\s+)?(?:fluctuat(?:ing|ion)|dropp(?:ing|ed)|drop|"
        r"unstable|instability|dip(?:ping)?|spik(?:ing|e)|low|high)|"
        r"unstable\s+voltage|low\s+voltage|high\s+voltage|"
        r"tripped\s+breaker|breaker\s+(?:keeps?\s+)?(?:tripped|tripping|trips?)|"
        r"blown\s+fuse|fault|damaged|jammed|corroded|cracked|broken|bent|torn)\b",
        check_negation=True,
    ),
)


def _normalize_text(text: str) -> str:
    """Lowercase and normalize internal whitespace for consistent matching."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_span_masked(start: int, end: int, masked: list[bool]) -> bool:
    """Return True if any character in [start, end) is already masked."""
    return any(masked[idx] for idx in range(start, end))


def _mark_span_masked(start: int, end: int, masked: list[bool]) -> None:
    """Mark all character positions in [start, end) as consumed."""
    for idx in range(start, end):
        masked[idx] = True


def _is_negated(text: str, start: int, matched_text: str) -> bool:
    """Check whether a matched positive symptom phrase is immediately negated."""
    if _NEGATIVE_FAULT_PHRASE_RE.match(matched_text):
        return False
    window_start = max(0, start - 32)
    prefix = text[window_start:start]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _mask_patterns(text: str, patterns: tuple[Pattern[str], ...]) -> str:
    """Replace matched spans with spaces to prevent false downstream matches."""
    chars = list(text)
    for pattern in patterns:
        for match in pattern.finditer(text):
            for idx in range(match.start(), match.end()):
                chars[idx] = " "
    return "".join(chars)


def classify_category(complaint: str) -> CategoryDecision:
    """Classify a maintenance complaint into Electrical, Mechanical, Sensor, or Unknown.

    Uses weighted, non-overlapping word-boundary regex matching with compound
    sensor masking so modifiers (such as "vibration sensor") do not inflate
    competing categories. Bare "motor" never triggers Electrical classification.

    Tie-breaking & ambiguity policy:
    1. If the top category score is below `MIN_CATEGORY_SCORE` (2), return Unknown.
    2. If a second category also scores >= `MIN_CATEGORY_SCORE` and
       `runner_up_score / top_score > AMBIGUITY_RATIO_THRESHOLD` (0.5), return
       Unknown instead of guessing between competing fault types.
    3. Otherwise, select the single dominant category deterministically.
    """
    normalized = _normalize_text(complaint)
    # Replace safe non-sensor compound phrases (e.g., "electrical noise", "spark plug")
    # so they cannot misdirect category scores.
    sanitized = _mask_patterns(normalized, _SAFE_NON_HAZARD_MASKS)

    scores: dict[str, int] = {"Electrical": 0, "Mechanical": 0, "Sensor": 0}
    matched_signals: dict[str, list[str]] = {
        "Electrical": [],
        "Mechanical": [],
        "Sensor": [],
    }

    # Global cross-category mask for compound sensor phrases so "vibration sensor"
    # counts strictly toward Sensor, not Mechanical.
    global_mask = [False] * len(sanitized)
    sensor_mask = [False] * len(sanitized)
    for rule in _COMPOUND_SENSOR_PATTERNS:
        for match in rule.pattern.finditer(sanitized):
            if _is_span_masked(match.start(), match.end(), sensor_mask):
                continue
            _mark_span_masked(match.start(), match.end(), sensor_mask)
            _mark_span_masked(match.start(), match.end(), global_mask)
            scores["Sensor"] += rule.weight
            matched_signals["Sensor"].append(match.group(0))

    # Match remaining category rules using per-category span masks to avoid
    # double-counting overlapping phrases (e.g., "conveyor belt" + "belt").
    for category_name, rules in CATEGORY_RULES.items():
        local_mask = list(sensor_mask) if category_name == "Sensor" else list(global_mask)
        for rule in rules:
            for match in rule.pattern.finditer(sanitized):
                if _is_span_masked(match.start(), match.end(), local_mask):
                    continue
                matched_text = match.group(0)
                if rule.check_negation and _is_negated(sanitized, match.start(), matched_text):
                    continue
                _mark_span_masked(match.start(), match.end(), local_mask)
                scores[category_name] += rule.weight
                matched_signals[category_name].append(matched_text)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    top_category, top_score = ranked[0]
    runner_up_category, runner_up_score = ranked[1]

    if top_score < MIN_CATEGORY_SCORE:
        return CategoryDecision(
            category="Unknown",
            scores=scores,
            matched_signals=matched_signals,
            is_ambiguous=False,
            reason=(
                "Insufficient domain-specific evidence to reliably map the "
                "complaint to Electrical, Mechanical, or Sensor."
            ),
        )

    if runner_up_score >= MIN_CATEGORY_SCORE:
        ratio = runner_up_score / top_score
        if ratio > AMBIGUITY_RATIO_THRESHOLD:
            return CategoryDecision(
                category="Unknown",
                scores=scores,
                matched_signals=matched_signals,
                is_ambiguous=True,
                reason=(
                    f"Ambiguous multi-fault evidence between {top_category} "
                    f"(score={top_score}) and {runner_up_category} "
                    f"(score={runner_up_score}); returning Unknown per ambiguity policy."
                ),
            )
        top_terms = ", ".join(matched_signals[top_category])
        return CategoryDecision(
            category=top_category,  # type: ignore[arg-type]
            scores=scores,
            matched_signals=matched_signals,
            is_ambiguous=False,
            reason=(
                f"Dominant evidence [{top_terms}] (score={top_score}) outweighed "
                f"secondary {runner_up_category} cues (score={runner_up_score})."
            ),
        )

    top_terms = ", ".join(matched_signals[top_category])
    return CategoryDecision(
        category=top_category,  # type: ignore[arg-type]
        scores=scores,
        matched_signals=matched_signals,
        is_ambiguous=False,
        reason=f"Matched {top_category} signal(s): {top_terms} (score={top_score}).",
    )


def _find_matching_signals(text: str, rules: tuple[WeightedRule, ...]) -> list[str]:
    """Collect unique rule labels matching non-negated spans in `text`."""
    found: list[str] = []
    seen_spans: list[tuple[int, int]] = []
    for rule in rules:
        for match in rule.pattern.finditer(text):
            matched_text = match.group(0)
            if rule.check_negation and _is_negated(text, match.start(), matched_text):
                continue
            span = (match.start(), match.end())
            if span in seen_spans:
                continue
            seen_spans.append(span)
            found.append(f"{rule.label} ('{matched_text}')")
    return found


def assign_priority(complaint: str) -> PriorityDecision:
    """Assign maintenance priority (High, Medium, Low) independently of category.

    Precedence order:
    1. High: safety hazards (smoke, fire, sparks, damaged electrical wiring),
       serious overheating, dangerous conditions, or equipment stopped/downtime.
       Isolated sensor readouts stopping (e.g., "sensor stopped responding") are
       masked so they do not trigger false High priority.
    2. Low override: explicit minor/non-critical qualifiers for ordinary
       observations (e.g., "minor noise", "routine calibration check") when no
       High-priority safety or downtime signal is present.
    3. Medium: reduced efficiency, unusual vibration/persistent noise, sensor
       malfunction/unresponsive, leaks, or faults needing maintenance.
    4. Low (default): no High or Medium indicators detected.
    """
    normalized = _normalize_text(complaint)
    # Mask safe compounds like "smoke detector" or "spark plug" so they never
    # trigger false High-priority fire/electrical hazard alerts.
    sanitized_for_high = _mask_patterns(normalized, _SAFE_NON_HAZARD_MASKS)
    # Also mask sensor-only "stopped responding/displaying" phrases so they map
    # to Medium rather than equipment-downtime High.
    sensor_stopped_mask = (
        re.compile(
            r"\b(?:(?:temperature|temp|pressure|vibration|speed|rpm|flow|level|"
            r"torque|position|proximity|optical|humidity|voltage|current|power|"
            r"gas|smoke|heat|oil\s+level)\s+)?"
            r"(?:sensors?|gauges?|transducers?|probes?|detectors?|meters?|transmitters?|"
            r"displays?|readouts?)\s+(?:has\s+|have\s+|is\s+)?stopped\s+"
            r"(?:working|responding|displaying|reporting|sending|reading|updating|recording)\b",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"\bstopped\s+(?:displaying|reporting|sending|recording|updating|reading)\s+"
            r"(?:any\s+|valid\s+|sensor\s+)?(?:readings?|measurements?|values?|data|signals?)\b",
            flags=re.IGNORECASE,
        ),
    )
    sanitized_for_high = _mask_patterns(sanitized_for_high, sensor_stopped_mask)

    high_matches = _find_matching_signals(sanitized_for_high, HIGH_PRIORITY_RULES)
    if high_matches:
        return PriorityDecision(
            priority="High",
            matched_signals=high_matches,
            reason=f"High-severity safety or downtime signal(s): {', '.join(high_matches)}.",
        )

    low_override_matches = _find_matching_signals(normalized, LOW_PRIORITY_OVERRIDE_RULES)
    if low_override_matches:
        return PriorityDecision(
            priority="Low",
            matched_signals=low_override_matches,
            reason=(
                "Explicit minor/non-critical indicator(s) with no safety or "
                f"downtime hazard: {', '.join(low_override_matches)}."
            ),
        )

    # Prevent the modifier "vibration" inside "vibration sensor" from being
    # reported as a mechanical vibration symptom in Medium priority rationales.
    vibration_sensor_modifier_mask = (
        re.compile(
            r"\bvibration(?=\s+(?:sensors?|gauges?|transducers?|probes?|"
            r"detectors?|meters?|monitors?)\b)",
            flags=re.IGNORECASE,
        ),
    )
    sanitized_for_medium = _mask_patterns(normalized, vibration_sensor_modifier_mask)
    medium_matches = _find_matching_signals(sanitized_for_medium, MEDIUM_PRIORITY_RULES)
    if medium_matches:
        return PriorityDecision(
            priority="Medium",
            matched_signals=medium_matches,
            reason=f"Moderate maintenance signal(s): {', '.join(medium_matches)}.",
        )

    return PriorityDecision(
        priority="Low",
        matched_signals=[],
        reason=(
            "No immediate safety, downtime, efficiency, vibration, noise, or "
            "sensor-malfunction indicators detected; defaulted to Low pending triage."
        ),
    )


class ComplaintClassifier(ABC):
    """Abstract interface allowing seamless future LLM provider integration."""

    @abstractmethod
    def classify(self, complaint: str) -> ClassificationResult:
        """Classify a complaint string into category, priority, and rationale."""


class RuleBasedClassifier(ComplaintClassifier):
    """Transparent deterministic rule-based baseline classifier."""

    def classify(self, complaint: str) -> ClassificationResult:
        """Run independent category and priority rule engines."""
        if not isinstance(complaint, str) or not complaint.strip():
            raise ValueError("Complaint must be a non-empty string.")
        category_decision = classify_category(complaint)
        priority_decision = assign_priority(complaint)
        return ClassificationResult(
            category=category_decision.category,
            priority=priority_decision.priority,
            category_decision=category_decision,
            priority_decision=priority_decision,
            provider="rule_based",
        )


class LLMNotConfiguredError(RuntimeError):
    """Raised when LLM mode is explicitly requested without a provider integration."""


class PlaceholderLLMClassifier(ComplaintClassifier):
    """Optional stub demonstrating where a real LLM provider plugs in later.

    Disabled by default and intentionally refuses to fake LLM predictions.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model

    def classify(self, complaint: str) -> ClassificationResult:
        """Raise an explicit error because no LLM backend is enabled in baseline."""
        raise LLMNotConfiguredError(
            "LLM classification is disabled in this baseline build. "
            "Set CLASSIFIER_BACKEND=rule_based or implement a concrete "
            "ComplaintClassifier provider using prompt.build_classification_prompt()."
        )


def get_classifier(backend: str | None = None) -> ComplaintClassifier:
    """Instantiate the configured classifier backend (defaults to rule-based)."""
    selected = (backend or os.getenv("CLASSIFIER_BACKEND", "rule_based")).strip().lower()
    if selected in ("rule_based", "rules", ""):
        return RuleBasedClassifier()
    if selected == "llm":
        return PlaceholderLLMClassifier(
            api_key=os.getenv("LLM_API_KEY"),
            model=os.getenv("LLM_MODEL"),
        )
    raise ValueError(
        f"Unsupported CLASSIFIER_BACKEND '{selected}'. Expected 'rule_based' or 'llm'."
    )


def classify_complaint(complaint: str) -> ClassificationResult:
    """Convenience function returning the baseline rule-based classification result."""
    return RuleBasedClassifier().classify(complaint)
