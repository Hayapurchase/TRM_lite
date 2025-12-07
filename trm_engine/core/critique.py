"""Error detection and weakness identification logic."""

import ollama
import re
from typing import List, Optional
from .models import Reflection, Critique
from .prompts import format_reflection_prompt, format_critique_prompt


class CritiqueEngine:
    """Engine for reflection and critique generation."""
    
    def __init__(
        self,
        model: str = "tinyllama:latest",
        temperature: float = 0.7,
        stream: bool = False
    ):
        """
        Initialize critique engine.
        
        Args:
            model: Ollama model name
            temperature: Sampling temperature
            stream: Whether to stream responses
        """
        self.model = model
        self.temperature = temperature
        self.stream = stream
    
    def reflect(
        self,
        question: str,
        solution: str
    ) -> Reflection:
        """
        Generate reflection on a solution.
        
        Args:
            question: Original question
            solution: Solution to reflect on
            
        Returns:
            Reflection object
        """
        prompt = format_reflection_prompt(question, solution)
        response = self._generate(prompt)
        
        # Parse reflection response
        weaknesses = self._extract_weaknesses(response)
        strengths = self._extract_strengths(response)
        priority = self._calculate_priority(weaknesses, response)
        
        return Reflection(
            weaknesses=weaknesses,
            strengths=strengths,
            priority=priority,
            analysis=response
        )
    
    def critique(
        self,
        question: str,
        solution: str,
        reflection: str
    ) -> Critique:
        """
        Generate formal critique.
        
        Args:
            question: Original question
            solution: Solution to critique
            reflection: Reflection analysis
            
        Returns:
            Critique object
        """
        prompt = format_critique_prompt(question, solution, reflection)
        response = self._generate(prompt)
        
        # Parse critique response
        errors = self._extract_errors(response)
        suggestions = self._extract_suggestions(response)
        severity = self._extract_severity(response)
        formal_check = self._check_formal_verification(response)
        
        return Critique(
            errors=errors,
            suggestions=suggestions,
            severity=severity,
            formal_check=formal_check
        )
    
    def _generate(self, prompt: str) -> str:
        """Generate response from Ollama."""
        try:
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": self.temperature}
            )
            return response.get("response", "")
        except Exception as e:
            raise RuntimeError(f"Error generating critique: {e}")
    
    def _extract_weaknesses(self, text: str) -> List[str]:
        """Extract weaknesses from reflection text."""
        weaknesses = []
        # Look for numbered lists or bullet points
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            # Match patterns like "1. weakness", "- weakness", "* weakness"
            if re.match(r'^[\d\-\*\.]\s+', line) or 'weakness' in line.lower():
                # Clean up the line
                cleaned = re.sub(r'^[\d\-\*\.]\s+', '', line)
                if cleaned and len(cleaned) > 10:  # Filter out very short items
                    weaknesses.append(cleaned)
        return weaknesses[:5]  # Limit to top 5
    
    def _extract_strengths(self, text: str) -> List[str]:
        """Extract strengths from reflection text."""
        strengths = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if re.match(r'^[\d\-\*\.]\s+', line) or 'strength' in line.lower():
                cleaned = re.sub(r'^[\d\-\*\.]\s+', '', line)
                if cleaned and len(cleaned) > 10:
                    strengths.append(cleaned)
        return strengths[:5]
    
    def _extract_errors(self, text: str) -> List[str]:
        """Extract errors from critique text."""
        errors = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if re.match(r'^[\d\-\*\.]\s+', line) or any(word in line.lower() for word in ['error', 'flaw', 'issue', 'problem']):
                cleaned = re.sub(r'^[\d\-\*\.]\s+', '', line)
                if cleaned and len(cleaned) > 10:
                    errors.append(cleaned)
        return errors[:5]
    
    def _extract_suggestions(self, text: str) -> List[str]:
        """Extract suggestions from critique text."""
        suggestions = []
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if re.match(r'^[\d\-\*\.]\s+', line) or any(word in line.lower() for word in ['suggest', 'improve', 'should', 'recommend']):
                cleaned = re.sub(r'^[\d\-\*\.]\s+', '', line)
                if cleaned and len(cleaned) > 10:
                    suggestions.append(cleaned)
        return suggestions[:5]
    
    def _extract_severity(self, text: str) -> str:
        """Extract severity level from critique."""
        text_lower = text.lower()
        if 'critical' in text_lower:
            return 'critical'
        elif 'high' in text_lower:
            return 'high'
        elif 'low' in text_lower:
            return 'low'
        else:
            return 'medium'
    
    def _calculate_priority(self, weaknesses: List[str], text: str) -> int:
        """Calculate priority level based on weaknesses."""
        if not weaknesses:
            return 0
        # Simple heuristic: more weaknesses = higher priority
        priority = len(weaknesses)
        if 'critical' in text.lower() or 'urgent' in text.lower():
            priority += 2
        return min(priority, 10)  # Cap at 10
    
    def _check_formal_verification(self, text: str) -> bool:
        """Check if formal verification passed."""
        text_lower = text.lower()
        if any(phrase in text_lower for phrase in ['passes', 'verified', 'correct', 'valid']):
            if not any(phrase in text_lower for phrase in ['not', 'fails', 'invalid', 'incorrect']):
                return True
        return False

