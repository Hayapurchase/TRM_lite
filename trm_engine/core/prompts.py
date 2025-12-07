"""Centralized prompt templates for all TRM reasoning stages."""

from typing import List

# Initial reasoning prompt
INITIAL_REASONING_PROMPT = """You are a careful problem solver. Analyze the following question and provide a detailed, step-by-step solution.

Question: {question}

Provide your reasoning and solution:"""

# Reflection prompt
REFLECTION_PROMPT = """You are a critical reviewer. Analyze the following solution and identify its weaknesses, strengths, and areas for improvement.

Question: {question}

Current Solution:
{solution}

Analyze this solution and provide:
1. List of weaknesses or gaps
2. List of strengths
3. Priority areas that need improvement
4. Overall assessment

Your reflection:"""

# Critique prompt
CRITIQUE_PROMPT = """You are a formal error detector. Perform a rigorous critique of the following solution, identifying logical errors, inconsistencies, and formal issues.

Question: {question}

Solution:
{solution}

Reflection Analysis:
{reflection}

Based on the reflection, identify:
1. Specific errors or logical flaws
2. Concrete suggestions for improvement
3. Severity assessment (low/medium/high/critical)
4. Whether the solution passes formal verification

Your critique:"""

# Refinement/Improvement prompt
REFINEMENT_PROMPT = """You are an expert problem solver. Given the original question, previous solution attempts, reflection, and critique, create an improved solution.

Question: {question}

Previous Solution:
{previous_solution}

Reflection:
{reflection}

Critique:
{critique}

Create an improved solution that addresses all identified weaknesses and errors. Provide a complete, refined answer:"""

# Self-consistency voting prompt
CONSISTENCY_VOTING_PROMPT = """You are evaluating multiple solution attempts to the same problem. Compare them and identify the best one.

Question: {question}

Solutions:
{solutions}

Compare these solutions and:
1. Identify which solution is most correct and complete
2. Explain why it's the best
3. Note any unique strengths of the chosen solution

Your evaluation:"""

# Training metadata prompts
TRAINING_INITIAL_PROMPT = """<|user|>
{question}
<|assistant|>
{reasoning}"""

TRAINING_REFLECTION_PROMPT = """<|user|>
Reflect on this solution to: {question}

Solution: {solution}
<|assistant|>
{reflection}"""

TRAINING_CRITIQUE_PROMPT = """<|user|>
Critique this solution to: {question}

Solution: {solution}
Reflection: {reflection}
<|assistant|>
{critique}"""

TRAINING_REFINEMENT_PROMPT = """<|user|>
Improve this solution to: {question}

Previous: {previous_solution}
Reflection: {reflection}
Critique: {critique}
<|assistant|>
{improved_solution}"""


def format_initial_prompt(question: str) -> str:
    """Format initial reasoning prompt."""
    return INITIAL_REASONING_PROMPT.format(question=question)


def format_reflection_prompt(question: str, solution: str) -> str:
    """Format reflection prompt."""
    return REFLECTION_PROMPT.format(question=question, solution=solution)


def format_critique_prompt(question: str, solution: str, reflection: str) -> str:
    """Format critique prompt."""
    return CRITIQUE_PROMPT.format(question=question, solution=solution, reflection=reflection)


def format_refinement_prompt(question: str, previous_solution: str, reflection: str, critique: str) -> str:
    """Format refinement prompt."""
    return REFINEMENT_PROMPT.format(
        question=question,
        previous_solution=previous_solution,
        reflection=reflection,
        critique=critique
    )


def format_consistency_prompt(question: str, solutions: List[str]) -> str:
    """Format consistency voting prompt."""
    solutions_text = "\n\n".join([f"Solution {i+1}:\n{sol}" for i, sol in enumerate(solutions)])
    return CONSISTENCY_VOTING_PROMPT.format(question=question, solutions=solutions_text)

