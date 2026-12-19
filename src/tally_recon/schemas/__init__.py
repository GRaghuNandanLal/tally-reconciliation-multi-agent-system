"""Pydantic v2 schemas.

* ``common``    shared types (Money, Quantity, enums)
* ``llm``       wire schemas the LLM must return (strict structured outputs)
* ``documents`` intake results and normalized PO / Invoice / GRN
* ``matching``  deterministic 3-way match inputs/outputs and the discrepancy policy
* ``review``    analysis, verification, approval decisions
* ``run``       graph state, audit records, SSE events, email draft
* ``api``       HTTP bodies, including the single ``ErrorResponse`` shape
"""
