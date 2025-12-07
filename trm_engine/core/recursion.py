"""Recursive reasoning controller with configurable iteration depth."""

from typing import Optional
from .models import ReasoningState


class RecursiveController:
    """Controls recursive reasoning iterations."""
    
    def __init__(self, max_iterations: int = 4):
        """
        Initialize recursive controller.
        
        Args:
            max_iterations: Maximum number of recursive iterations
        """
        self.max_iterations = max_iterations
    
    def should_continue(
        self,
        state: ReasoningState,
        iteration: int
    ) -> bool:
        """
        Determine if recursion should continue.
        
        Args:
            state: Current reasoning state
            iteration: Current iteration number
            
        Returns:
            True if recursion should continue
        """
        if iteration >= self.max_iterations:
            return False
        
        if state.converged:
            return False
        
        return True
    
    def check_convergence(
        self,
        state: ReasoningState,
        threshold: float = 0.95
    ) -> bool:
        """
        Check if reasoning has converged.
        
        Args:
            state: Current reasoning state
            threshold: Similarity threshold for convergence (0.0-1.0)
            
        Returns:
            True if converged
        """
        if len(state.history) < 2:
            return False
        
        # Simple convergence check: if last two solutions are very similar
        # or if no errors in last critique
        if state.critiques:
            last_critique = state.critiques[-1]
            if not last_critique.errors and len(state.history) >= 2:
                return True
        
        # TODO: Implement more sophisticated convergence detection
        # (e.g., semantic similarity, error reduction rate)
        
        return False

