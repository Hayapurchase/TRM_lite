"""Command-line interface for TRM engine."""

import click
import json
from pathlib import Path
from typing import Optional

from ..core.engine import TRMEngine
from ..training.finetune import FineTuner
from ..training.export_gguf import GGUFExporter
from ..training.dataset import DatasetLoader, SyntheticDataGenerator


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """TRM Recursive Reasoning Engine CLI."""
    pass


@cli.command()
@click.argument("question")
@click.option("--model", default="tinyllama:latest", help="Ollama model name")
@click.option("--steps", default=4, type=int, help="Number of recursive steps")
@click.option("--temperature", default=0.7, type=float, help="Sampling temperature")
@click.option("--output", "-o", help="Output file path (JSON)")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
def solve(question, model, steps, temperature, output, verbose):
    """Solve a problem using TRM recursive reasoning."""
    click.echo(f"Solving: {question}")
    click.echo(f"Model: {model}, Steps: {steps}, Temperature: {temperature}\n")
    
    engine = TRMEngine(
        model=model,
        temperature=temperature,
        max_iterations=steps
    )
    
    def callback(state):
        if verbose:
            click.echo(f"\n[Iteration {state.iteration}]")
            click.echo(f"Solution: {state.current_solution.content[:200]}...")
            if state.reflections:
                click.echo(f"Weaknesses: {len(state.reflections[-1].weaknesses)}")
            if state.critiques:
                click.echo(f"Errors: {len(state.critiques[-1].errors)}")
    
    state = engine.solve(question, max_iterations=steps, callback=callback if verbose else None)
    
    click.echo("\n" + "="*60)
    click.echo("FINAL SOLUTION")
    click.echo("="*60)
    click.echo(state.current_solution.content)
    click.echo("\n" + "="*60)
    click.echo(f"Iterations: {state.iteration}")
    click.echo(f"Converged: {state.converged}")
    
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        result = {
            "question": state.question,
            "solution": state.current_solution.content,
            "iteration": state.iteration,
            "converged": state.converged,
            "history": [
                {
                    "iteration": sol.iteration,
                    "content": sol.content,
                    "timestamp": sol.timestamp.isoformat()
                }
                for sol in state.history
            ],
            "reflections": [
                {
                    "weaknesses": r.weaknesses,
                    "strengths": r.strengths,
                    "priority": r.priority,
                    "analysis": r.analysis
                }
                for r in state.reflections
            ],
            "critiques": [
                {
                    "errors": c.errors,
                    "suggestions": c.suggestions,
                    "severity": c.severity,
                    "formal_check": c.formal_check
                }
                for c in state.critiques
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        click.echo(f"\nResults saved to: {output_path}")


@cli.command()
@click.argument("question")
@click.option("--model", default="tinyllama:latest", help="Ollama model name")
@click.option("--steps", default=4, type=int, help="Number of recursive steps")
@click.option("--votes", default=5, type=int, help="Number of parallel runs for voting")
@click.option("--temperature", default=0.7, type=float, help="Sampling temperature")
@click.option("--output", "-o", help="Output file path (JSON)")
def consistency(question, model, steps, votes, temperature, output):
    """Solve with self-consistency voting."""
    click.echo(f"Solving with consistency voting: {question}")
    click.echo(f"Model: {model}, Steps: {steps}, Votes: {votes}\n")
    
    engine = TRMEngine(
        model=model,
        temperature=temperature,
        max_iterations=steps
    )
    
    state = engine.solve_with_consistency(
        question,
        num_votes=votes,
        max_iterations=steps
    )
    
    click.echo("\n" + "="*60)
    click.echo("VOTED SOLUTION")
    click.echo("="*60)
    click.echo(state.current_solution.content)
    click.echo("\n" + "="*60)
    click.echo(f"Iterations: {state.iteration}")
    click.echo(f"Votes: {votes}")
    
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        result = {
            "question": state.question,
            "solution": state.current_solution.content,
            "iteration": state.iteration,
            "num_votes": votes,
            "voted": True
        }
        
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        click.echo(f"\nResults saved to: {output_path}")


@cli.command()
@click.argument("dataset_path")
@click.option("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", help="Base model name")
@click.option("--epochs", default=3, type=int, help="Number of epochs")
@click.option("--batch-size", default=4, type=int, help="Batch size")
@click.option("--learning-rate", default=2e-4, type=float, help="Learning rate")
@click.option("--use-lora/--no-lora", default=True, help="Use LoRA")
@click.option("--output-dir", default="./models/finetuned", help="Output directory")
def train(dataset_path, base_model, epochs, batch_size, learning_rate, use_lora, output_dir):
    """Fine-tune the model on a dataset."""
    click.echo("Starting fine-tuning...")
    click.echo(f"Dataset: {dataset_path}")
    click.echo(f"Base model: {base_model}")
    click.echo(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}")
    click.echo(f"LoRA: {use_lora}\n")
    
    tuner = FineTuner(
        base_model=base_model,
        output_dir=output_dir,
        use_lora=use_lora
    )
    
    config = tuner.train(
        dataset_path,
        num_epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate
    )
    
    click.echo("\nTraining configuration saved!")
    click.echo(f"Config: {Path(output_dir) / 'training_config.json'}")
    click.echo("\nTo start training, run:")
    click.echo(f"  litgpt finetune --config {Path(output_dir) / 'training_config.json'}")


@cli.command()
@click.option("--base", required=True, help="Path to base HuggingFace model")
@click.option("--lora", help="Path to LoRA adapter (optional)")
@click.option("--out", default="./output/tinyllama-trm.gguf", help="Output GGUF file")
@click.option("--llama-cpp-path", help="Path to llama.cpp directory")
@click.option("--model-type", default="llama", help="Model type")
@click.option("--outtype", default="f16", help="Quantization type")
def export_gguf(base, lora, out, llama_cpp_path, model_type, outtype):
    """Export model to GGUF format."""
    click.echo("Exporting to GGUF format...")
    click.echo(f"Base model: {base}")
    if lora:
        click.echo(f"LoRA adapter: {lora}")
    click.echo(f"Output: {out}\n")
    
    exporter = GGUFExporter(llama_cpp_path=llama_cpp_path)
    
    try:
        if lora:
            output_path = exporter.export_with_lora(
                base,
                lora,
                Path(out).name,
                model_type,
                outtype
            )
        else:
            output_path = exporter.export(
                base,
                Path(out).name,
                model_type,
                outtype
            )
        
        click.echo(f"\n✓ Successfully exported to: {output_path}")
    except Exception as e:
        click.echo(f"\n✗ Export failed: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument("traces_path")
@click.option("--output", "-o", required=True, help="Output training data file")
@click.option("--format", default="json", type=click.Choice(["json", "jsonl"]), help="Output format")
def generate_training_data(traces_path, output, format):
    """Generate training data from reasoning traces."""
    click.echo(f"Generating training data from: {traces_path}")
    
    loader = DatasetLoader()
    generator = SyntheticDataGenerator()
    
    traces = loader.load_json_reasoning_traces(traces_path)
    click.echo(f"Loaded {len(traces)} reasoning traces")
    
    examples = generator.generate_from_reasoning_traces(traces)
    click.echo(f"Generated {len(examples)} training examples")
    
    generator.save_training_data(examples, output, format)
    click.echo(f"Saved to: {output}")


def main():
    """Entry point for CLI."""
    cli()


if __name__ == "__main__":
    main()

