"""文档解析：PDF 渲染与三条提取路线、入库检查、Office 内容渲染与元数据规范。"""

from .probes import PROBE_RE, extract_probes, check_extraction, row_fidelity, char_error_rate
from .pdf_text import EmptyTextLayerError, extract_text_layer, extract_with_headings

__all__ = [
    "PROBE_RE", "extract_probes", "check_extraction", "row_fidelity", "char_error_rate",
    "EmptyTextLayerError", "extract_text_layer", "extract_with_headings",
]
