"""生成阶段的约束：证据编号与引用校验、派生值、结构化答案、拒答信号、冲突处置与约束流水线。"""

from .citations import entities, sentences, check_answer, locate, number_evidence
from .derived import classify_value, DERIVED_RE
from .structured import ANSWER_SCHEMA, validate_structured, retry_prompt
from .refusal import RetrievalSignal, should_refuse, refusal_record, REFUSAL_TEMPLATE
from .conflicts import FactBlock, detect_conflicts, resolve

__all__ = ["entities", "sentences", "check_answer", "locate", "number_evidence", "classify_value", "DERIVED_RE",
           "ANSWER_SCHEMA", "validate_structured", "retry_prompt", "RetrievalSignal", "should_refuse",
           "refusal_record", "REFUSAL_TEMPLATE", "FactBlock", "detect_conflicts", "resolve"]
