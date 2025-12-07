"""Dataset loading and synthetic data generation for TRM training."""

import json
import os
from typing import List, Dict, Any, Optional, Iterator
from pathlib import Path


class DatasetLoader:
    """Load various dataset formats for training."""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize dataset loader.
        
        Args:
            data_dir: Optional directory containing datasets
        """
        self.data_dir = Path(data_dir) if data_dir else None
    
    def load_text_dataset(self, file_path: str) -> List[str]:
        """
        Load a text dataset (one question per line).
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of questions/problems
        """
        path = Path(file_path)
        if self.data_dir:
            path = self.data_dir / path
        
        with open(path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        return lines
    
    def load_json_reasoning_traces(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load JSON reasoning traces from TRM runs.
        
        Expected format:
        [
            {
                "question": "...",
                "solutions": [...],
                "reflections": [...],
                "critiques": [...]
            },
            ...
        ]
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            List of reasoning trace dictionaries
        """
        path = Path(file_path)
        if self.data_dir:
            path = self.data_dir / path
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "traces" in data:
            return data["traces"]
        else:
            return [data]
    
    def load_instruction_dataset(self, file_path: str) -> List[Dict[str, str]]:
        """
        Load instruction-following dataset.
        
        Expected format: JSON with "instruction" and "output" fields.
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            List of instruction dictionaries
        """
        path = Path(file_path)
        if self.data_dir:
            path = self.data_dir / path
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return data
        else:
            return [data]


class SyntheticDataGenerator:
    """Generate synthetic TRM-style instruction data."""
    
    def __init__(self):
        """Initialize synthetic data generator."""
        pass
    
    def generate_from_reasoning_traces(
        self,
        traces: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """
        Generate training examples from reasoning traces.
        
        Args:
            traces: List of reasoning trace dictionaries
            
        Returns:
            List of training examples in instruction format
        """
        examples = []
        
        for trace in traces:
            question = trace.get("question", "")
            solutions = trace.get("solutions", [])
            reflections = trace.get("reflections", [])
            critiques = trace.get("critiques", [])
            
            # Generate initial reasoning example
            if solutions:
                examples.append({
                    "instruction": question,
                    "output": solutions[0] if isinstance(solutions[0], str) else solutions[0].get("content", "")
                })
            
            # Generate reflection examples
            for i, reflection in enumerate(reflections):
                if i < len(solutions):
                    sol_content = solutions[i] if isinstance(solutions[i], str) else solutions[i].get("content", "")
                    ref_content = reflection if isinstance(reflection, str) else reflection.get("analysis", "")
                    
                    examples.append({
                        "instruction": f"Reflect on this solution to: {question}\n\nSolution: {sol_content}",
                        "output": ref_content
                    })
            
            # Generate critique examples
            for i, critique in enumerate(critiques):
                if i < len(solutions) and i < len(reflections):
                    sol_content = solutions[i] if isinstance(solutions[i], str) else solutions[i].get("content", "")
                    ref_content = reflections[i] if isinstance(reflections[i], str) else reflections[i].get("analysis", "")
                    crit_content = critique if isinstance(critique, str) else "\n".join(critique.get("suggestions", []))
                    
                    examples.append({
                        "instruction": f"Critique this solution to: {question}\n\nSolution: {sol_content}\nReflection: {ref_content}",
                        "output": crit_content
                    })
            
            # Generate refinement examples
            for i in range(1, len(solutions)):
                prev_sol = solutions[i-1] if isinstance(solutions[i-1], str) else solutions[i-1].get("content", "")
                new_sol = solutions[i] if isinstance(solutions[i], str) else solutions[i].get("content", "")
                
                ref_content = reflections[i-1] if i-1 < len(reflections) else ""
                ref_content = ref_content if isinstance(ref_content, str) else ref_content.get("analysis", "")
                
                crit_content = critiques[i-1] if i-1 < len(critiques) else ""
                crit_content = crit_content if isinstance(crit_content, str) else "\n".join(crit_content.get("suggestions", []))
                
                examples.append({
                    "instruction": f"Improve this solution to: {question}\n\nPrevious: {prev_sol}\nReflection: {ref_content}\nCritique: {crit_content}",
                    "output": new_sol
                })
        
        return examples
    
    def save_training_data(
        self,
        examples: List[Dict[str, str]],
        output_path: str,
        format: str = "json"
    ):
        """
        Save training data to file.
        
        Args:
            examples: List of training examples
            output_path: Output file path
            format: Output format ("json" or "jsonl")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for example in examples:
                    f.write(json.dumps(example, ensure_ascii=False) + '\n')
        else:  # json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(examples, f, indent=2, ensure_ascii=False)

