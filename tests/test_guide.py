"""The guide in docs/ stays in sync with the graph (no model calls)."""

import re

from systems.workflow import build_workflow
from utils.make_guide_images import GUIDE_FILE, IMAGE_DIR, NODE_DIAGRAMS, build_images

GRAPH_NODES = [node for node in build_workflow().get_graph().nodes if node not in ("__start__", "__end__")]


def test_every_node_has_a_section_and_a_diagram():
    sections = set(re.findall(r"^### `(\w+)`", GUIDE_FILE.read_text(encoding="utf-8"), flags=re.MULTILINE))
    assert set(GRAPH_NODES) <= sections, "add a '### `node`' section to docs/langgraph_langchain.md"
    assert set(GRAPH_NODES) <= set(NODE_DIAGRAMS), "add the node to NODE_DIAGRAMS in utils/make_guide_images.py"


def test_every_image_the_guide_uses_is_drawn(tmp_path):
    used = set(re.findall(r"\]\(img/([\w.]+\.png)\)", GUIDE_FILE.read_text(encoding="utf-8")))
    drawn = {path.name for path in build_images(tmp_path)}
    assert used <= drawn
    assert used <= {path.name for path in IMAGE_DIR.glob("*.png")}, "run: python -m utils.make_guide_images"
