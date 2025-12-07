"""Main TRMEngine class orchestrating the recursive reasoning loop."""

import ollama
from typing import Optional, Dict, Any, Callable
from .models import ReasoningState, Solution, Reflection, Critique
from .prompts import (
    format_initial_prompt,
    format_reflection_prompt,
    format_critique_prompt,
    format_refinement_prompt
)
from .recursion import RecursiveController
from .critique import CritiqueEngine
from .consistency import ConsistencyVoter


class TRMEngine:
    """Main TRM (Tree of Reasoning Method) engine."""
    
    def __init__(
        self,
        model: str = "tinyllama:latest",
        temperature: float = 0.7,
        max_iterations: int = 4,
        stream: bool = False
    ):
        """
        Initialize TRM engine.
        
        Args:
            model: Ollama model name (default: tinyllama:latest)
            temperature: Sampling temperature (0.0-1.0)
            max_iterations: Maximum recursion depth
            stream: Whether to stream responses
        """
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.stream = stream
        self.recursive_controller = RecursiveController(max_iterations)
        self.critique_engine = CritiqueEngine(model, temperature, stream)
        self.consistency_voter = ConsistencyVoter(model, temperature, stream)
    
    def solve(
        self,
        question: str,
        max_iterations: Optional[int] = None,
        callback: Optional[Callable[[ReasoningState], None]] = None
    ) -> ReasoningState:
        """
        Solve a problem using TRM recursive reasoning.
        
        Args:
            question: The problem/question to solve
            max_iterations: Override default max iterations
            callback: Optional callback function called after each iteration
            
        Returns:
            ReasoningState with final solution
        """
        iterations = max_iterations or self.max_iterations
        
        # Initialize state
        state = ReasoningState(
            question=question,
            current_solution=Solution(content="", iteration=0),
            max_iterations=iterations
        )
        
        # Generate initial solution
        initial_prompt = format_initial_prompt(question)
        initial_response = self._generate(initial_prompt)
        
        state.current_solution = Solution(
            content=initial_response,
            iteration=0
        )
        state.history.append(state.current_solution)
        
        if callback:
            callback(state)
        
        # Recursive improvement loop
        for iteration in range(1, iterations + 1):
            state.iteration = iteration
            
            # Reflection
            reflection = self.critique_engine.reflect(
                question,
                state.current_solution.content
            )
            state.reflections.append(reflection)
            
            # Critique
            critique = self.critique_engine.critique(
                question,
                state.current_solution.content,
                reflection.analysis
            )
            state.critiques.append(critique)
            
            # Improvement
            refinement_prompt = format_refinement_prompt(
                question,
                state.current_solution.content,
                reflection.analysis,
                "\n".join(critique.suggestions)
            )
            improved_response = self._generate(refinement_prompt)
            
            # Create new solution
            new_solution = Solution(
                content=improved_response,
                iteration=iteration
            )
            state.history.append(new_solution)
            state.current_solution = new_solution
            
            if callback:
                callback(state)
            
            # Check for convergence (simple heuristic: no new errors)
            if not critique.errors and iteration >= 2:
                state.converged = True
                break
        
        return state
    
    def solve_with_consistency(
        self,
        question: str,
        num_votes: int = 5,
        max_iterations: Optional[int] = None
    ) -> ReasoningState:
        """
        Solve with self-consistency voting across multiple runs.
        
        Args:
            question: The problem/question to solve
            num_votes: Number of parallel reasoning runs
            max_iterations: Override default max iterations
            
        Returns:
            ReasoningState with voted best solution
        """
        iterations = max_iterations or self.max_iterations
        
        # Run multiple reasoning processes
        states = []
        for _ in range(num_votes):
            state = self.solve(question, max_iterations=iterations)
            states.append(state)
        
        # Vote on best solution
        solutions = [s.current_solution.content for s in states]
        voted_solution = self.consistency_voter.vote(question, solutions)
        
        # Return the state with the voted solution
        best_state = states[0]
        best_state.current_solution = Solution(
            content=voted_solution,
            iteration=best_state.iteration,
            metadata={"consistency_votes": num_votes, "voted": True}
        )
        
        return best_state
    
    def _generate(self, prompt: str) -> str:
        """Generate response from Ollama model."""
        try:
            if self.stream:
                response = ollama.generate(
                    model=self.model,
                    prompt=prompt,
                    options={"temperature": self.temperature},
                    stream=True
                )
                # Collect streamed response
                full_response = ""
                for chunk in response:
                    if "response" in chunk:
                        full_response += chunk["response"]
                return full_response
            else:
                response = ollama.generate(
                    model=self.model,
                    prompt=prompt,
                    options={"temperature": self.temperature}
                )
                return response.get("response", "")
        except Exception as e:
            raise RuntimeError(f"Error generating response from Ollama: {e}")
    
    def stream_solve(
        self,
        question: str,
        max_iterations: Optional[int] = None
    ):
        """
        Solve with streaming output (generator).
        
        Args:
            question: The problem/question to solve
            max_iterations: Override default max iterations
            
        Yields:
            Tuples of (stage, content) where stage is 'initial', 'reflection', 'critique', 'refinement'
        """
        iterations = max_iterations or self.max_iterations
        
        # Initial solution
        initial_prompt = format_initial_prompt(question)
        for chunk in ollama.generate(
            model=self.model,
            prompt=initial_prompt,
            options={"temperature": self.temperature},
            stream=True
        ):
            if "response" in chunk:
                yield ("initial", chunk["response"])
        
        # TODO: Implement streaming for recursive loop
        # This would require refactoring to support streaming in critique and refinement

