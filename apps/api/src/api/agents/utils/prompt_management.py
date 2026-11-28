"""Load prompts from YAML files and render them as Jinja templates
(see notebooks/week2/05-Prompt-Versioning.ipynb).

Each YAML file has a `metadata` block (name, version, ...) and a `prompts` block
with one or more Jinja templates:

    metadata:
      name: RAG Prompt
      version: 1.0.0
    prompts:
      rag: |
        ... {{ question }} ...
"""

from pathlib import Path

import yaml
from jinja2 import StrictUndefined, Template

# prompts live next to the agents, independent of the current working directory
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt_file(yaml_file: str) -> dict:
    """Read a prompt YAML file from PROMPTS_DIR (re-read on every call, so edits apply without a restart)."""
    with open(PROMPTS_DIR / yaml_file) as file:
        return yaml.safe_load(file)


def prompt_template_config(yaml_file: str, prompt_key: str) -> Template:
    """Return the Jinja template stored under prompts.<prompt_key> in yaml_file."""
    config = load_prompt_file(yaml_file)
    template_content = config["prompts"][prompt_key]
    # StrictUndefined: a missing variable raises instead of rendering as an empty string
    return Template(template_content, undefined=StrictUndefined)


def prompt_metadata(yaml_file: str) -> dict:
    """Return the metadata block (name, version, description, author) of a prompt file."""
    return load_prompt_file(yaml_file).get("metadata") or {}
