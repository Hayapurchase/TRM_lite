"""Data models for TRM reasoning states and structures."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class Solution(BaseModel):
    """Represents a reasoning solution at any stage."""
    content: str = Field(..., description="The solution text")
    iteration: int = Field(..., description="Iteration number (0 = initial)")
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Reflection(BaseModel):
    """Reflection analysis identifying weaknesses."""
    weaknesses: List[str] = Field(..., description="List of identified weaknesses")
    strengths: List[str] = Field(default_factory=list, description="List of identified strengths")
    priority: int = Field(default=0, description="Priority level (higher = more critical)")
    analysis: str = Field(..., description="Overall reflection analysis")


class Critique(BaseModel):
    """Formal critique with error detection."""
    errors: List[str] = Field(..., description="List of detected errors")
    suggestions: List[str] = Field(..., description="List of improvement suggestions")
    severity: str = Field(default="medium", description="Error severity: low, medium, high, critical")
    formal_check: bool = Field(default=False, description="Whether formal verification passed")


class ReasoningState(BaseModel):
    """Complete state of a reasoning process."""
    question: str = Field(..., description="Original question/problem")
    current_solution: Solution = Field(..., description="Current best solution")
    history: List[Solution] = Field(default_factory=list, description="History of all solutions")
    reflections: List[Reflection] = Field(default_factory=list, description="Reflection history")
    critiques: List[Critique] = Field(default_factory=list, description="Critique history")
    iteration: int = Field(default=0, description="Current iteration number")
    max_iterations: int = Field(default=4, description="Maximum iterations")
    converged: bool = Field(default=False, description="Whether reasoning has converged")
    metadata: Dict[str, Any] = Field(default_factory=dict)

