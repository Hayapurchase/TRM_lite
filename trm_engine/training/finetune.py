"""Fine-tuning orchestration using LitGPT."""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any
import torch


class FineTuner:
    """Fine-tune models using LitGPT framework."""
    
    def __init__(
        self,
        base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        output_dir: str = "./models/finetuned",
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05
    ):
        """
        Initialize fine-tuner.
        
        Args:
            base_model: HuggingFace model name or path
            output_dir: Directory to save fine-tuned model
            use_lora: Whether to use LoRA for efficient training
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout rate
        """
        self.base_model = base_model
        self.output_dir = Path(output_dir)
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def prepare_dataset(
        self,
        dataset_path: str,
        format: str = "json"
    ) -> str:
        """
        Prepare dataset for LitGPT training.
        
        Args:
            dataset_path: Path to training dataset
            format: Dataset format ("json" or "jsonl")
            
        Returns:
            Path to prepared dataset
        """
        # LitGPT expects specific formats
        # This is a placeholder - actual implementation depends on LitGPT's data format
        prepared_path = self.output_dir / "prepared_dataset.jsonl"
        
        # Convert to LitGPT format if needed
        # For now, just copy/validate the dataset
        dataset_path = Path(dataset_path)
        
        if format == "json":
            with open(dataset_path, 'r') as f:
                data = json.load(f)
            
            with open(prepared_path, 'w') as f:
                for item in data:
                    # Convert to LitGPT format
                    formatted = self._format_for_litgpt(item)
                    f.write(json.dumps(formatted) + '\n')
        else:
            # Already jsonl, just copy
            import shutil
            shutil.copy(dataset_path, prepared_path)
        
        return str(prepared_path)
    
    def _format_for_litgpt(self, item: Dict[str, str]) -> Dict[str, str]:
        """Format training example for LitGPT."""
        # LitGPT typically uses instruction/input/output format
        instruction = item.get("instruction", "")
        output = item.get("output", "")
        
        return {
            "instruction": instruction,
            "input": "",
            "output": output
        }
    
    def train(
        self,
        dataset_path: str,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        max_seq_length: int = 512,
        gradient_accumulation_steps: int = 1
    ):
        """
        Train the model.
        
        Args:
            dataset_path: Path to training dataset
            num_epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            max_seq_length: Maximum sequence length
            gradient_accumulation_steps: Gradient accumulation steps
        """
        # Note: This is a simplified interface
        # Actual LitGPT training requires more setup
        
        prepared_dataset = self.prepare_dataset(dataset_path)
        
        # Check if CUDA is available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Training on device: {device}")
        print(f"Base model: {self.base_model}")
        print(f"Using LoRA: {self.use_lora}")
        print(f"Output directory: {self.output_dir}")
        
        # Actual training would call LitGPT's training script
        # For now, this is a placeholder that shows the expected interface
        
        training_config = {
            "model_name": self.base_model,
            "data_path": prepared_dataset,
            "output_dir": str(self.output_dir),
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_seq_length": max_seq_length,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "use_lora": self.use_lora,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout
        }
        
        # Save training config
        config_path = self.output_dir / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(training_config, f, indent=2)
        
        print("\nTraining configuration saved. To actually train, run:")
        print(f"  litgpt finetune --config {config_path}")
        print("\nOr use the LitGPT CLI directly with the prepared dataset.")
        
        return training_config
    
    def convert_ollama_to_hf(
        self,
        ollama_model: str = "tinyllama:latest",
        output_path: Optional[str] = None
    ) -> str:
        """
        Convert Ollama model to HuggingFace format.
        
        Note: This requires the model to be available in HuggingFace format.
        For tinyllama, use: TinyLlama/TinyLlama-1.1B-Chat-v1.0
        
        Args:
            ollama_model: Ollama model name
            output_path: Optional output path for converted model
            
        Returns:
            Path to HuggingFace model
        """
        # Ollama models are typically already based on HF models
        # For tinyllama, the HF equivalent is TinyLlama/TinyLlama-1.1B-Chat-v1.0
        
        if output_path is None:
            output_path = self.output_dir / "base_model"
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Note: Ollama models are typically based on HuggingFace models.")
        print(f"For {ollama_model}, use the HuggingFace equivalent:")
        print(f"  {self.base_model}")
        print(f"\nTo download the model, use:")
        print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
        print(f"  model = AutoModelForCausalLM.from_pretrained('{self.base_model}')")
        print(f"  tokenizer = AutoTokenizer.from_pretrained('{self.base_model}')")
        print(f"  model.save_pretrained('{output_path}')")
        print(f"  tokenizer.save_pretrained('{output_path}')")
        
        return str(output_path)

