# Stage 2 Architecture

## Functional separation
- **Knowledge base:** persistent validated memory.
- **Retrieval:** candidate generation.
- **Value model:** predicts `P(success | state, skill)`.
- **Search:** composes recovery sequences.
- **LLM teacher:** discovers genuinely new recovery knowledge.
- **Execution validator:** determines truth and controls knowledge admission.

## Data flow
```text
state/history
→ retrieve relevant cases/skills
→ value-score candidate skills
→ rank/search
→ execute
→ verify
   ├─ success → update KB statistics
   └─ failure → try next candidate
                → if known candidates exhausted/low-value
                  → LLM teacher
                  → execute
                  → verify
                  → successful proposal enters KB
```

## Stage 1 compatibility
Keep the Stage 1 engineered 18-feature representation initially so the architecture—not perception—is the manipulated factor.

## Critical invariant
Deleting or replacing a learned value model must never delete validated recovery memory.

## Initial modules
- `knowledge_base.py`: persistent case storage and integrity checks.
- `retrieval.py`: exact/nearest recovery retrieval.
- `value_model.py`: fit and score `P(success|state,skill)`.
- `recovery_search.py`: greedy selection and shallow sequence search.

## First milestone
Frozen Stage 1 four-skill KB → explicit retrieval → select correct recovery → execute in the same environment → compare with frozen Stage 1 XGBoost.
