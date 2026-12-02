"""Role interpretation with explicit scores and ambiguity reporting."""

from __future__ import annotations

import torch

from .cluster_analysis_v1 import EPSILON, _cluster_profile


ROLE_MARGIN = 0.10
MIN_CONFIDENCE = 0.35


def assign_roles_v2(data, assignments: torch.Tensor) -> dict[int, dict[str, object]]:
    """Assign roles using normalized profile scores and report uncertainty.

    The labels remain heuristic. A cluster is marked ambiguous when its best
    role score is weak or too close to the second-best score.
    """
    cluster_ids = sorted(set(assignments.tolist()))
    profiles: dict[int, dict[str, float]] = {}
    members: dict[int, torch.Tensor] = {}
    for cluster_id in cluster_ids:
        members[cluster_id] = torch.where(assignments == cluster_id)[0]
        if len(members[cluster_id]):
            profiles[cluster_id] = _cluster_profile(
                data, data.role_features[members[cluster_id]].mean(dim=0)
            )

    hub_values = [profile["hub_index"] for cluster_id, profile in profiles.items() if cluster_id != -1]
    hub_min = min(hub_values, default=0.0)
    hub_max = max(hub_values, default=1.0)

    roles: dict[int, dict[str, object]] = {}
    for cluster_id in cluster_ids:
        member_indices = members[cluster_id]
        profile = profiles[cluster_id]
        if cluster_id == -1:
            role = "coinbase-like"
            scores = {"collector-like": 0.0, "distributor-like": 0.0, "hub-like": 0.0, "user-like": 0.0}
            confidence = 1.0
            margin = 1.0
        else:
            direction = profile["directionality"]
            balance = max(0.0, min(1.0, profile["balance"]))
            relative_hub = (
                (profile["hub_index"] - hub_min) / (hub_max - hub_min + EPSILON)
            )
            relative_hub = max(0.0, min(1.0, relative_hub))
            scores = {
                "collector-like": max(direction, 0.0),
                "distributor-like": max(-direction, 0.0),
                "hub-like": balance * relative_hub,
                "user-like": balance * (1.0 - relative_hub),
            }
            total = sum(scores.values())
            if total > EPSILON:
                scores = {key: value / total for key, value in scores.items()}
            ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            best_role, best_score = ordered[0]
            second_score = ordered[1][1]
            confidence = float(best_score)
            margin = float(best_score - second_score)
            role = best_role if confidence >= MIN_CONFIDENCE and margin >= ROLE_MARGIN else "ambiguous"

        activity_scores = data.role_features[member_indices, 0] + data.role_features[member_indices, 1]
        representative_index = member_indices[activity_scores.argmax()].item()
        roles[cluster_id] = {
            "role": role,
            "size": int(len(member_indices)),
            "representative": data.node_names[representative_index],
            "confidence": confidence,
            "margin_to_second_role": margin,
            "role_scores": scores,
            "evidence": {
                **profile,
                "role_confidence": confidence,
                "role_margin": margin,
                "role_margin_threshold": ROLE_MARGIN,
                "minimum_confidence": MIN_CONFIDENCE,
            },
        }
    return roles
