"""Example scripts demonstrating TRM engine features."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from trm_engine.core.engine import TRMEngine
from trm_engine.training.dataset import DatasetLoader, SyntheticDataGenerator
from trm_engine.training.finetune import FineTuner
from trm_engine.training.export_gguf import GGUFExporter


def example_recursive_reasoning():
    """Example: Basic recursive reasoning."""
    print("="*60)
    print("Example 1: Recursive Reasoning")
    print("="*60)
    
    question = "If a train travels 120 miles in 2 hours, and another train travels 180 miles in 3 hours, which train is faster?"
    
    engine = TRMEngine(
        model="tinyllama:latest",
        temperature=0.7,
        max_iterations=3
    )
    
    def print_progress(state):
        print(f"\n[Iteration {state.iteration}]")
        print(f"Solution preview: {state.current_solution.content[:150]}...")
        if state.reflections:
            print(f"  Weaknesses identified: {len(state.reflections[-1].weaknesses)}")
        if state.critiques:
            print(f"  Errors found: {len(state.critiques[-1].errors)}")
    
    state = engine.solve(question, callback=print_progress)
    
    print("\n" + "="*60)
    print("FINAL SOLUTION")
    print("="*60)
    print(state.current_solution.content)
    print(f"\nIterations: {state.iteration}")
    print(f"Converged: {state.converged}")


def example_logic_puzzle():
    """Example: Logic puzzle solving."""
    print("\n" + "="*60)
    print("Example 2: Logic Puzzle")
    print("="*60)
    
    puzzle = """Three people are in a room: Alice, Bob, and Charlie. 
    Alice says: "Bob is lying."
    Bob says: "Charlie is lying."
    Charlie says: "Alice and Bob are both lying."
    Who is telling the truth?"""
    
    engine = TRMEngine(
        model="tinyllama:latest",
        temperature=0.5,  # Lower temperature for more logical reasoning
        max_iterations=4
    )
    
    state = engine.solve(puzzle)
    
    print("\nSOLUTION:")
    print(state.current_solution.content)
    print(f"\nCompleted in {state.iteration} iterations")


def example_consistency_voting():
    """Example: Self-consistency voting."""
    print("\n" + "="*60)
    print("Example 3: Self-Consistency Voting")
    print("="*60)
    
    question = "What is the square root of 144?"
    
    engine = TRMEngine(
        model="tinyllama:latest",
        temperature=0.7,
        max_iterations=3
    )
    
    print(f"Running {5} parallel reasoning processes...")
    state = engine.solve_with_consistency(question, num_votes=5)
    
    print("\nVOTED SOLUTION:")
    print(state.current_solution.content)
    print(f"\nVotes: 5, Iterations: {state.iteration}")


def example_training_data_generation():
    """Example: Generate training data from reasoning traces."""
    print("\n" + "="*60)
    print("Example 4: Training Data Generation")
    print("="*60)
    
    # Example reasoning trace
    example_trace = {
        "question": "What is 2+2?",
        "solutions": [
            {"content": "2+2 equals 4. This is basic arithmetic."},
            {"content": "2+2 = 4. This is a fundamental mathematical fact."}
        ],
        "reflections": [
            {"analysis": "The solution is correct but could be more detailed."}
        ],
        "critiques": [
            {"suggestions": ["Add more explanation", "Provide context"]}
        ]
    }
    
    generator = SyntheticDataGenerator()
    examples = generator.generate_from_reasoning_traces([example_trace])
    
    print(f"Generated {len(examples)} training examples:")
    for i, example in enumerate(examples[:3], 1):
        print(f"\nExample {i}:")
        print(f"  Instruction: {example['instruction'][:80]}...")
        print(f"  Output: {example['output'][:80]}...")


def example_finetuning():
    """Example: Fine-tuning setup."""
    print("\n" + "="*60)
    print("Example 5: Fine-Tuning Setup")
    print("="*60)
    
    tuner = FineTuner(
        base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        output_dir="./models/finetuned",
        use_lora=True
    )
    
    # This would prepare the dataset and create training config
    print("Fine-tuner initialized:")
    print(f"  Base model: {tuner.base_model}")
    print(f"  Output dir: {tuner.output_dir}")
    print(f"  Using LoRA: {tuner.use_lora}")
    print("\nTo train, provide a dataset and call tuner.train()")


def example_gguf_export():
    """Example: GGUF export."""
    print("\n" + "="*60)
    print("Example 6: GGUF Export")
    print("="*60)
    
    exporter = GGUFExporter(output_dir="./output")
    
    print("GGUF Exporter initialized")
    print(f"  Output directory: {exporter.output_dir}")
    print("\nTo export a model:")
    print("  exporter.export(model_path, output_name='model.gguf')")
    print("\nTo export with LoRA:")
    print("  exporter.export_with_lora(base_path, lora_path, output_name='model.gguf')")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("TRM Engine Examples")
    print("="*60)
    print("\nNote: These examples require Ollama to be running with tinyllama:latest")
    print("Install Ollama from https://ollama.ai")
    print("Then run: ollama pull tinyllama\n")
    
    try:
        # Example 1: Basic recursive reasoning
        example_recursive_reasoning()
        
        # Example 2: Logic puzzle
        example_logic_puzzle()
        
        # Example 3: Consistency voting
        example_consistency_voting()
        
        # Example 4: Training data generation
        example_training_data_generation()
        
        # Example 5: Fine-tuning setup
        example_finetuning()
        
        # Example 6: GGUF export
        example_gguf_export()
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure Ollama is running and tinyllama:latest is available")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

