"""内容层安全：入库扫描（指令模式、文档头完整性、数值冲突）、权限过滤与缓存键。"""

from .ingest import INSTRUCTION_PATTERNS, scan_instructions, header_missing, extract_maint_facts, numeric_conflicts
from .acl import allowed, search_with_acl, cache_key

__all__ = ["INSTRUCTION_PATTERNS", "scan_instructions", "header_missing", "extract_maint_facts",
           "numeric_conflicts", "allowed", "search_with_acl", "cache_key"]
