"""Base Pydantic model forbidding unknown or misspelled configuration keys."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Pydantic base schema that rejects undeclared fields at load time."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
