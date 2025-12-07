"""Self-consistency voting across multiple reasoning runs."""

import ollama
from typing import List
from .prompts import format_consistency_prompt


class ConsistencyVoter:
    """Votes on best solution from multiple reasoning runs."""
    
    def __init__(
        self,
        model: str = "tinyllama:latest",
        temperature: float = 0.3,  # Lower temperature for more deterministic voting
        stream: bool = False
    ):
        """
        Initialize consistency voter.
        
        Args:
            model: Ollama model name
            temperature: Sampling temperature (lower for voting)
            stream: Whether to stream responses
        """
        self.model = model
        self.temperature = temperature
        self.stream = stream
    
    def vote(
        self,
        question: str,
        solutions: List[str]
    ) -> str:
        """
        Vote on the best solution from multiple candidates.
        
        Args:
            question: Original question
            solutions: List of candidate solutions
            
        Returns:
            The best solution (selected by voting)
        """
        if len(solutions) == 1:
            return solutions[0]
        
        # Generate voting prompt
        prompt = format_consistency_prompt(question, solutions)
        
        # Get vote from model
        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": self.temperature}
            )
            vote_text = response.get("response", "")
            
            # Extract which solution was chosen
            best_solution_idx = self._extract_solution_index(vote_text, len(solutions))
            
            if best_solution_idx is not None and 0 <= best_solution_idx < len(solutions):
                return solutions[best_solution_idx]
            else:
                # Fallback: return first solution if parsing fails
                return solutions[0]
        except Exception as e:
            # Fallback on error
            return solutions[0]
    
    def _extract_solution_index(self, vote_text: str, num_solutions: int) -> int:
        """Extract which solution number was chosen."""
        import re
        
        # Look for patterns like "Solution 1", "solution #2", "first solution", etc.
        text_lower = vote_text.lower()
        
        # Try to find explicit number
        for i in range(1, num_solutions + 1):
            if f"solution {i}" in text_lower or f"solution #{i}" in text_lower:
                return i - 1  # Convert to 0-indexed
        
        # Try ordinal words
        ordinals = ["first", "second", "third", "fourth", "fifth"]
        for idx, ordinal in enumerate(ordinals[:num_solutions]):
            if ordinal in text_lower:
                return idx
        
        # Default to first solution
        return 0

