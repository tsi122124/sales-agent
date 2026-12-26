"""Registries: the owner, the products and the agents are data files checked against schemas.

An entry that fails its schema is never loaded. A bad product or agent file is skipped and
reported. A bad owner file stops the agent, because without it no rule can be enforced.
A new product is a new file in registry/products/, run by the same agents.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sales_agent.config import ROOT

REGISTRY_DIR = ROOT / "registry"

ToolKind = Literal[
    "read", "ask", "internal", "message", "quote", "calendar", "approval", "order", "record", "other_write", "delegate"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Claim(Strict):
    id: str
    text: str
    evidence: list[str] = Field(min_length=1)


class Price(Strict):
    amount: float | None = None  # None: no approved price, so any quote needs the owner
    currency: str = "USD"
    unit: str = ""


class Product(Strict):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    delivers: str
    for_whom: str
    price: Price
    discount_needs_approval: bool = True
    delivery_channel: str
    evidence_repo: str
    claims: list[Claim] = Field(min_length=1)
    limits: list[str] = Field(min_length=1)


class Rule(Strict):
    id: str = Field(pattern=r"^R[0-9]+$")
    text: str
    owner: str
    scope: Literal["business", "product", "agent"]
    enforced_by: Literal["code", "prompt"]


class Goal(Strict):
    text: str
    measure: str
    target: int = Field(gt=0)
    weeks: int = Field(gt=0)


# The rules sales_agent/policy.py has a check for. A rule marked enforced_by: code that is not here
# would be a promise in the settings that no code keeps, so the registry refuses to load it.
CODE_CHECKS = {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R10", "R11", "R13", "R14", "R15", "R16", "R17"}


class Owner(Strict):
    name: str
    goal: Goal
    follow_up_cap_per_week: int = Field(ge=0)
    lead_every_days: int = Field(default=2, ge=1)
    approval_polls_per_event: int = Field(default=5, ge=0)
    discovery_questions: list[str] = []
    broadcast_each_phase: bool = True
    team: list[str] = []
    rules: list[Rule] = Field(min_length=1)

    @property
    def code_rules(self) -> set[str]:
        """The rules code enforces in this run: only those the owner's settings mark enforced_by: code."""
        return {rule.id for rule in self.rules if rule.enforced_by == "code"}


class ContextRecipe(Strict):
    sources: list[str] = Field(min_length=1)
    max_chars: int = Field(gt=1000)
    keeps_out: list[str] = []


class AgentRecord(Strict):
    id: str = Field(pattern=r"^[a-z]+$")
    role: str
    handles: list[str]
    max_steps: int = Field(gt=0, le=12)
    tool_kinds: list[ToolKind] = Field(min_length=1)
    instructions: str
    context: ContextRecipe


class RegistryError(Exception):
    pass


@dataclass
class Registry:
    owner: Owner
    products: dict[str, Product]
    agents: dict[str, AgentRecord]
    errors: list[str] = field(default_factory=list)

    def agent_for(self, event_kind: str) -> AgentRecord:
        for agent in self.agents.values():
            if event_kind in agent.handles:
                return agent
        return self.agents["lead"]


def _read(path: Path) -> object:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_registry(root: Path = REGISTRY_DIR) -> Registry:
    try:
        owner = Owner.model_validate(_read(root / "owner.yaml"))
    except (OSError, ValidationError, yaml.YAMLError) as error:
        raise RegistryError(f"owner.yaml is invalid, the agent cannot start: {error}") from error
    unknown = sorted(owner.code_rules - CODE_CHECKS)
    if unknown:
        raise RegistryError(
            f"owner.yaml marks {unknown} enforced_by: code, but no code check exists for them. "
            "Mark them prompt, or add the check to policy.py and to CODE_CHECKS."
        )

    errors: list[str] = []
    products: dict[str, Product] = {}
    for path in sorted((root / "products").glob("*.yaml")):
        try:
            product = Product.model_validate(_read(path))
            products[product.id] = product
        except (ValidationError, yaml.YAMLError) as error:
            errors.append(f"products/{path.name} skipped: {error}")

    agents: dict[str, AgentRecord] = {}
    for path in sorted((root / "agents").glob("*.yaml")):
        try:
            agent = AgentRecord.model_validate(_read(path))
            agents[agent.id] = agent
        except (ValidationError, yaml.YAMLError) as error:
            errors.append(f"agents/{path.name} skipped: {error}")

    if "lead" not in agents:
        raise RegistryError("no valid lead agent record, the agent cannot start")
    if not products:
        raise RegistryError("no valid product record, the agent cannot start")
    return Registry(owner, products, agents, errors)
