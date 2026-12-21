"""Preserve frozen ranking plus bounded source-distance advisory in functional mode."""
from carp_v15_capabilities import rank as old_rank

def rank(req,alternatives,score):
    result=old_rank(req,alternatives,score)
    if req["provider"]=="library" and req["reuse_policy"]=="functional":
        for row in result["ranked"]:
            match=[m for m in req["library_matches"] if m["actions"]==row["actions"] and m["skill_id"] in row["library_ids"]]
            if len(match)!=1:raise ValueError("Ambiguous library provenance")
            row["similarity_penalty"]=match[0]["similarity_penalty"]
            row["arbitration_cost"]+=row["similarity_penalty"]
        result["ranked"].sort(key=lambda r:(r["arbitration_cost"],len(r["actions"]),r["actions"]))
    return result
