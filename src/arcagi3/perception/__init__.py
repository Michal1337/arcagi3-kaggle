"""Game-agnostic perception: turns frames into exact facts plus heuristic object-level summaries.

Nothing here knows what any object *means*; semantics are the LLM's hypotheses.
"""

from arcagi3.perception.components import Component, components, object_type
from arcagi3.perception.diff import ChangeReport, describe_change
from arcagi3.perception.frame import Scale, crop_text, detect_scale, to_text
from arcagi3.perception.world import World, world, world_changes

__all__ = [
    "ChangeReport",
    "Component",
    "Scale",
    "World",
    "components",
    "crop_text",
    "describe_change",
    "detect_scale",
    "object_type",
    "to_text",
    "world",
    "world_changes",
]
