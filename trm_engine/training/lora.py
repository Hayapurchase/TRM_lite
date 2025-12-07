"""LoRA adapter management."""

import os
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
import torch
from peft import LoraConfig, get_peft_model, PeftModel, TaskType


class LoRAManager:
    """Manage LoRA adapters for efficient fine-tuning."""
    
    def __init__(self, base_model_path: str):
        """
        Initialize LoRA manager.
        
        Args:
            base_model_path: Path to base HuggingFace model
        """
        self.base_model_path = Path(base_model_path)
        self.adapters_dir = self.base_model_path.parent / "lora_adapters"
        self.adapters_dir.mkdir(parents=True, exist_ok=True)
    
    def create_lora_config(
        self,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
        target_modules: Optional[List[str]] = None
    ) -> LoraConfig:
        """
        Create LoRA configuration.
        
        Args:
            r: LoRA rank
            alpha: LoRA alpha scaling parameter
            dropout: LoRA dropout rate
            target_modules: List of module names to apply LoRA to
            
        Returns:
            LoRA configuration object
        """
        if target_modules is None:
            # Default for TinyLlama
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none"
        )
        
        return config
    
    def apply_lora(
        self,
        model,
        config: Optional[LoraConfig] = None,
        adapter_name: str = "default"
    ):
        """
        Apply LoRA adapter to model.
        
        Args:
            model: Base model to apply LoRA to
            config: LoRA configuration (creates default if None)
            adapter_name: Name for this adapter
            
        Returns:
            Model with LoRA adapter applied
        """
        if config is None:
            config = self.create_lora_config()
        
        peft_model = get_peft_model(model, config)
        
        # Save adapter
        adapter_path = self.adapters_dir / adapter_name
        peft_model.save_pretrained(str(adapter_path))
        
        return peft_model
    
    def load_lora_adapter(
        self,
        model,
        adapter_path: str
    ):
        """
        Load and apply a saved LoRA adapter.
        
        Args:
            model: Base model
            adapter_path: Path to saved LoRA adapter
            
        Returns:
            Model with adapter loaded
        """
        adapter_path = Path(adapter_path)
        
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}")
        
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        return peft_model
    
    def merge_lora_weights(
        self,
        model,
        adapter_path: str,
        output_path: Optional[str] = None
    ):
        """
        Merge LoRA weights into base model.
        
        Args:
            model: Base model
            adapter_path: Path to LoRA adapter
            output_path: Path to save merged model
            
        Returns:
            Merged model
        """
        peft_model = self.load_lora_adapter(model, adapter_path)
        
        # Merge weights
        merged_model = peft_model.merge_and_unload()
        
        if output_path:
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(output_path))
            
            # Also save tokenizer if available
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(self.base_model_path)
                tokenizer.save_pretrained(str(output_path))
            except:
                pass
        
        return merged_model
    
    def stack_adapters(
        self,
        model,
        adapter_paths: List[str],
        output_name: str = "stacked"
    ):
        """
        Stack multiple LoRA adapters.
        
        Args:
            model: Base model
            adapter_paths: List of adapter paths to stack
            output_name: Name for stacked adapter
            
        Returns:
            Model with stacked adapters
        """
        peft_model = model
        
        for i, adapter_path in enumerate(adapter_paths):
            if i == 0:
                peft_model = self.load_lora_adapter(model, adapter_path)
            else:
                peft_model.load_adapter(adapter_path, adapter_name=f"adapter_{i}")
        
        # Save stacked adapter
        stacked_path = self.adapters_dir / output_name
        peft_model.save_pretrained(str(stacked_path))
        
        return peft_model
    
    def list_adapters(self) -> List[str]:
        """List all available adapters."""
        adapters = []
        if self.adapters_dir.exists():
            for item in self.adapters_dir.iterdir():
                if item.is_dir():
                    adapters.append(item.name)
        return adapters

